"""Hardware readings for GET /metrics, sampled once a second on a background thread.

GPU readings come from NVML through ctypes; CPU, RAM and disk from psutil, falling back to /proc.
Chip sensors (temperatures, fans, power, voltages) come from /sys/class/hwmon on Linux only.
Unreadable values are None and never stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import os
import platform
import re
import shutil
import sys
import threading
import time

HISTORY = 60


# ------------------------------------------------------------------------------------------------ NVML
_nvml_lock = threading.Lock()
_nvml_lib = None
_nvml_ready = False


def _load_nvml():
    """Load and initialize the NVML shared library once per process; None when unavailable."""
    global _nvml_lib, _nvml_ready
    with _nvml_lock:
        if _nvml_ready:
            return _nvml_lib
        names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        if sys.platform == "win32":
            # Windows ships NVML as nvml.dll (System32); the .so names never load there, which left
            # /metrics with an empty gpus list and the dashboard showing "No GPU readings".
            names = ["nvml.dll"]
            nvml_dll = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvml.dll")
            if os.path.exists(nvml_dll):
                names.insert(0, nvml_dll)
        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if lib is None:
            _nvml_ready = True
            return None
        try:
            init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
            if init() != 0:
                return None                             # transient init failure: may retry later
        except (AttributeError, OSError):
            _nvml_ready = True
            return None
        _nvml_lib = lib
        _nvml_ready = True
        return lib


class _Nvml:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class MemV2(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index=0):
        self.lib = _load_nvml()
        self.dev = None
        if self.lib is None:
            return
        try:
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    class Pci(ctypes.Structure):
        _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                    ("bus_id", ctypes.c_char * 32)]

    def ok(self):
        return self.lib is not None and self.dev is not None

    def bus_id(self):
        """The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by."""
        p = self.Pci()
        try:
            fn = getattr(self.lib, "nvmlDeviceGetPciInfo_v3", None) or self.lib.nvmlDeviceGetPciInfo
            if fn(self.dev, ctypes.byref(p)) == 0:
                return f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.0"
        except (AttributeError, OSError):
            pass
        return None

    def _ull(self, fn, *args):
        v = ctypes.c_ulonglong()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def _ecc(self, error_type):
        """Aggregate ECC error count for one type (0 corrected, 1 uncorrected); None when the card has no ECC."""
        return self._ull("nvmlDeviceGetTotalEccErrors", ctypes.c_uint(error_type), ctypes.c_uint(1))  # AGGREGATE

    def throttle(self):
        """Why the clocks are held down now, in words ("" when nothing holds them; None when NVML cannot say)."""
        bits = self._ull("nvmlDeviceGetCurrentClocksEventReasons")
        if bits is None:
            bits = self._ull("nvmlDeviceGetCurrentClocksThrottleReasons")
        if bits is None:
            return None
        return ", ".join(name for bit, name in THROTTLE_REASONS if bits & bit)

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def driver_version(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def cuda_version(self):
        """The newest CUDA the driver supports, as "13.3"."""
        v = ctypes.c_int()
        for fn in ("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"):
            try:
                if getattr(self.lib, fn)(ctypes.byref(v)) == 0:
                    return f"{v.value // 1000}.{v.value % 1000 // 10}"
            except (AttributeError, OSError):
                continue
        return None

    def read(self):
        out = {}
        u = self.Util()
        try:
            if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
                out["util"] = u.gpu
        except (AttributeError, OSError):
            pass
        mem_ok = False
        fn_v2 = getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if fn_v2 is not None:
            m2 = self.MemV2(version=ctypes.sizeof(self.MemV2) | (2 << 24))
            try:
                if fn_v2(self.dev, ctypes.byref(m2)) == 0:
                    out["mem_used"], out["mem_total"] = m2.used, m2.total
                    mem_ok = True
            except (AttributeError, OSError):
                pass
        if not mem_ok:
            m = self.Mem()
            try:
                if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                    out["mem_used"], out["mem_total"] = m.used, m.total
            except (AttributeError, OSError):
                pass
        out["temp"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))          # NVML_TEMPERATURE_GPU
        out["fan"] = self._uint("nvmlDeviceGetFanSpeed")                                  # % of max; no fan index
        mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = mw / 1000.0 if mw is not None else None
        lim = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        out["power_limit"] = lim / 1000.0 if lim is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")        # drops at idle
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        rx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(1))                 # NVML_PCIE_UTIL_RX_BYTES, KB/s
        tx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(0))
        out["pcie_rx_mb"] = rx / 1024.0 if rx is not None else None
        out["pcie_tx_mb"] = tx / 1024.0 if tx is not None else None
        out["sm_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(1))           # NVML_CLOCK_SM, MHz
        out["mem_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(2))          # NVML_CLOCK_MEM
        out["ecc_corrected"] = self._ecc(0)                                                 # NVML_MEMORY_ERROR_TYPE_CORRECTED
        out["ecc_uncorrected"] = self._ecc(1)                                               # NVML_MEMORY_ERROR_TYPE_UNCORRECTED
        out["throttle"] = self.throttle()
        return out


# NVML's clock event reasons that hold the clocks down (an idle card's low clocks and a set application clock are not)
THROTTLE_REASONS = ((0x4, "power cap"), (0x8, "hardware slowdown"), (0x10, "sync boost"), (0x20, "thermal"),
                    (0x40, "hardware thermal"), (0x80, "power brake"))


def gpu_reader(index=0):
    """The card's readings, from NVML."""
    return _Nvml(index)


def machine_cards(factory=gpu_reader) -> list[dict]:
    """Every card a `gpu` setting can name, in use or not, as {"index", "name", "gib"}: nvidia-smi's numbers, or the places in
    CUDA_VISIBLE_DEVICES when the server was started with it. [] when they are not known."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        lib, count = _load_nvml(), ctypes.c_uint()
        try:
            if lib is None or (getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount)(ctypes.byref(count)) != 0:
                return []
        except (AttributeError, OSError):
            return []
        numbers = list(range(count.value))
    elif all(x.strip().isascii() and x.strip().isdigit() for x in visible.split(",")):
        numbers = [int(x) for x in visible.split(",")]
    else:                                               # none, or named by UUID
        return []
    out = []
    for place, number in enumerate(numbers):
        card = factory(number)
        if card.ok():
            total = card.read().get("mem_total")
            out.append({"index": place, "name": (card.name() or "GPU").removeprefix("NVIDIA ").removeprefix("GeForce "),
                        "gib": round(total / 2**30) if total else None})
    return out


# ------------------------------------------------------------------------------------------------ hwmon sensors
# What `sensors` reports, read straight from sysfs: one entry per chip, each with its temp/fan/power/voltage
# readings in ordinary units. Linux only; [] on Windows, when there is no hwmon, or when nothing reads.
_HWMON_INPUT = re.compile(r"^(temp|fan|power|in|voltage)(\d+)_input$")
_HWMON_DEFAULT_LABEL = {"temp": "temp", "fan": "fan", "power": "power", "in": "voltage", "voltage": "voltage"}


def read_sensors(root="/sys/class/hwmon"):
    """Every hwmon chip's readings as [{"name", "readings": [{"label", "kind", "value"}]}]; [] when none can be read."""
    if sys.platform == "win32" or not os.path.isdir(root):
        return []
    chips = []
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []
    for entry in entries:
        if not entry.startswith("hwmon"):
            continue
        d = os.path.join(root, entry)
        try:
            with open(os.path.join(d, "name"), encoding="utf-8", errors="replace") as fp:
                chip = fp.read().strip()
        except OSError:
            continue
        try:
            files = sorted(os.listdir(d))
        except OSError:
            continue
        readings = []
        for name in files:
            m = _HWMON_INPUT.match(name)
            if not m:
                continue
            kind, index = m.group(1), m.group(2)
            try:
                with open(os.path.join(d, name), encoding="ascii", errors="replace") as fp:
                    raw = int(fp.read().strip())
            except (OSError, ValueError):
                continue
            label = _HWMON_DEFAULT_LABEL[kind] + index
            try:
                with open(os.path.join(d, f"{kind}{index}_label"), encoding="utf-8", errors="replace") as fp:
                    text = fp.read().strip()
                if text:
                    label = text
            except OSError:
                pass
            if kind == "temp":
                readings.append({"label": label, "kind": "temp", "value": raw / 1000.0})
            elif kind == "fan":
                readings.append({"label": label, "kind": "fan", "value": raw})
            elif kind == "power":
                readings.append({"label": label, "kind": "power", "value": raw / 1_000_000.0})
            else:  # in / voltage: millivolts
                readings.append({"label": label, "kind": "voltage", "value": raw / 1000.0})
        if chip and readings:
            chips.append({"name": chip, "readings": readings})
    return chips


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fp:
                for line in fp:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


def _cpu_freqs(root="/sys/devices/system/cpu"):
    """Per-core current clock in MHz plus governor and max clock from cpufreq; None off Linux or when unreadable."""
    if sys.platform == "win32" or not os.path.isdir(root):
        return None

    def _read(path):
        try:
            with open(path, encoding="ascii", errors="replace") as fp:
                return fp.read().strip()
        except OSError:
            return None

    freqs = []
    try:
        entries = sorted((e for e in os.listdir(root) if re.fullmatch(r"cpu\d+", e)),
                         key=lambda e: int(e[3:]))
    except OSError:
        return None
    for entry in entries:
        value = _read(os.path.join(root, entry, "cpufreq", "scaling_cur_freq"))
        if value is not None:
            try:
                freqs.append(int(value) // 1000)
            except ValueError:
                pass
    if not freqs:
        return None
    max_freq = _read(os.path.join(root, "cpu0", "cpufreq", "cpuinfo_max_freq"))
    try:
        max_freq = int(max_freq) // 1000 if max_freq else None
    except ValueError:
        max_freq = None
    return {"freqs": freqs, "governor": _read(os.path.join(root, "cpu0", "cpufreq", "scaling_governor")),
            "max_freq": max_freq}


def _net_totals(path="/proc/net/dev"):
    """{interface: (rx bytes, tx bytes, rx dropped)} from /proc/net/dev; loopback excluded. None when unreadable."""
    totals = {}
    try:
        with open(path, encoding="ascii", errors="replace") as fp:
            for line in fp:
                parts = line.split()
                if len(parts) < 17 or not parts[0].endswith(":") or parts[0] == "lo:":
                    continue
                try:
                    totals[parts[0][:-1]] = (int(parts[1]), int(parts[9]), int(parts[4]))
                except ValueError:
                    continue
    except OSError:
        return None
    return totals or None


def _swap_and_load():
    """(swap used bytes, swap total bytes, (load 1/5/15 m)) from /proc/meminfo and getloadavg; Nones when unreadable."""
    used = total = None
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as fp:
            info = dict(line.split(":", 1) for line in fp if ":" in line)
        total = int(info["SwapTotal"].split()[0]) * 1024
        used = total - int(info["SwapFree"].split()[0]) * 1024
    except (OSError, KeyError, ValueError, IndexError):
        used = total = None
    try:
        loads = tuple(float(v) for v in os.getloadavg())
    except (OSError, AttributeError, ValueError):
        loads = (None, None, None)
    return used, total, loads


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        try:
            with open("/proc/stat", encoding="ascii", errors="replace") as fp:
                f = [int(x) for x in fp.readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as fp:
                info = dict(line.split(":", 1) for line in fp if ":" in line)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError, IndexError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
GPU_KEYS = ("util", "mem_used", "mem_total", "temp", "fan", "power", "power_limit", "pcie_gen", "pcie_gen_max",
            "pcie_width", "pcie_rx_mb", "pcie_tx_mb", "sm_clock", "mem_clock", "ecc_corrected", "ecc_uncorrected",
            "throttle")
SERIES = ("tok_s", "prefill_tok_s_mean", "disk_read_mb", "disk_write_mb", "ram_used", "cpu_freq_mean")      # series kept as history
GPU_SERIES = ("util", "power", "temp", "fan", "mem_used", "pcie_rx_mb", "pcie_tx_mb", "sm_clock", "mem_clock")     # per-card series kept as history


def _r2(v):
    return round(v, 2) if isinstance(v, float) else v


class Telemetry:
    def __init__(self, extra=None, gpu_indices=None, gpu_factory=gpu_reader, tick=None):
        """`extra()` returns the server's own speeds, recorded each second. `gpu_indices`: the engine's cards
        (NVML numbering); `gpu_factory(index)` returns a reader with ok(), read(), name() and optionally
        driver_version(), cuda_version(). `tick()` runs after each sample (the server's high-water marks)."""
        self.extra, self.tick = extra, tick
        self.mem_peak: dict[int, int] = {}              # each card's most memory used since the sampler started
        self.lock = threading.Lock()
        self.now: dict = {"gpus": [], "cpu": None, "cpu_cores": None, "ram_used": None, "ram_total": None, "ram_cached": None,
                          "disk_read_mb": None, "disk_write_mb": None, "disk_total": None, "disk_used": None,
                          "disk_free": None, "sensors": [], "cpu_freqs": None, "cpu_governor": None, "cpu_max_freq": None,
                          "network": [], "swap_used": None, "swap_total": None,
                          "load_1m": None, "load_5m": None, "load_15m": None,
                          "ram_hist": [], "cpu_freq_hist": [], "network_hist": {}}       # a sample's keys, before the first sample
        self.hist = {k: collections.deque(maxlen=HISTORY) for k in SERIES}
        self.slot_hist = collections.deque(maxlen=HISTORY)     # per sample: each slot's tok/s
        self.gpus = [(i, g) for i, g in ((i, gpu_factory(i)) for i in dict.fromkeys(gpu_indices or [0])) if g.ok()]
        self.gpu_hist = {i: {k: collections.deque(maxlen=HISTORY) for k in GPU_SERIES} for i, _ in self.gpus}
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        first = self.gpus[0][1] if self.gpus else None
        self.static = {
            "gpus": [{"index": i, "name": g.name(), "bus": g.bus_id() if hasattr(g, "bus_id") else None}
                     for i, g in self.gpus],
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "driver": first.driver_version() if hasattr(first, "driver_version") else None,
            "cuda": first.cuda_version() if hasattr(first, "cuda_version") else None,
        }
        self._disk_prev = None
        self._net_prev = None
        self.net_hist: dict[str, collections.deque] = {}       # per interface: (rx_mb, tx_mb) per sample
        self._stopped = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        """End the sampling thread; the readings taken so far stay readable."""
        self._stopped.set()

    def stopped(self) -> bool:
        return self._stopped.is_set()

    @staticmethod
    def _proc_disk_totals(path="/proc/diskstats"):
        """(read bytes, write bytes) over whole disks in /proc/diskstats; None when it cannot be read.

        Loop, RAM, device-mapper and partition rows are skipped: a partition's sectors would double-count
        its disk, and loop devices are not storage. Sectors are 512 bytes."""
        read_sectors = write_sectors = 0
        seen = False
        try:
            with open(path, encoding="ascii", errors="replace") as fp:
                for line in fp:
                    parts = line.split()
                    if len(parts) < 14:
                        continue
                    name = parts[2]
                    if name.startswith(("loop", "ram", "dm-")) or re.search(r"\d+$", name) and not re.match(
                            r"^(sd[a-z]+|vd[a-z]+|hd[a-z]+|nvme\d+n\d+|mmcblk\d+)$", name):
                        continue
                    try:
                        read_sectors += int(parts[5])
                        write_sectors += int(parts[9])
                    except ValueError:
                        continue
                    seen = True
        except OSError:
            return None
        return (read_sectors * 512, write_sectors * 512) if seen else None

    def _disk_rates(self):
        """(disk read MB/s, disk write MB/s) since the last call; (None, None) on the first call or when unreadable."""
        if self.ps:
            try:
                c = self.ps.disk_io_counters()
            except (OSError, RuntimeError):
                return None, None
            if c is None:
                return None, None
            current = (c.read_bytes, c.write_bytes)
        else:
            current = self._proc_disk_totals()
            if current is None:
                return None, None
        t = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (t, *current)
        if prev is None or t <= prev[0]:
            return None, None
        return (max(0.0, (current[0] - prev[1]) / (t - prev[0]) / 2**20),
                max(0.0, (current[1] - prev[2]) / (t - prev[0]) / 2**20))

    def _net_rates(self, path="/proc/net/dev"):
        """Per-interface [{name, rx_mb, tx_mb, rx_total, tx_total, rx_drop}] rates since the last call.

        Rates are None on the first call; totals always carry the cumulative counters."""
        current = _net_totals(path)
        if current is None:
            return []
        t = time.monotonic()
        prev, self._net_prev = self._net_prev, (t, current)
        out = []
        for name, (rx, tx, drop) in sorted(current.items()):
            if prev is None or t <= prev[0] or name not in prev[1]:
                rx_mb = tx_mb = None
            else:
                prx, ptx, _ = prev[1][name]
                rx_mb = max(0.0, (rx - prx) / (t - prev[0]) / 2**20)
                tx_mb = max(0.0, (tx - ptx) / (t - prev[0]) / 2**20)
            out.append({"name": name, "rx_mb": rx_mb, "tx_mb": tx_mb, "rx_total": rx, "tx_total": tx, "rx_drop": drop})
        return out

    @staticmethod
    def _disk_capacity():
        """(total, used, free) bytes of the root filesystem; (None, None, None) when unreadable."""
        try:
            usage = shutil.disk_usage("/")
        except OSError:
            return None, None, None
        return usage.total, usage.used, usage.free

    def sample(self):
        s = {"gpus": []}
        for i, g in self.gpus:
            try:
                r = g.read()
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                r = {}
            s["gpus"].append({"index": i, **{k: r.get(k) for k in GPU_KEYS}})
        s["cpu"] = s["ram_used"] = s["ram_total"] = None
        s["cpu_cores"] = s["ram_cached"] = None
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                s["cpu_cores"] = self.ps.cpu_percent(interval=None, percpu=True)    # by logical processor
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
                s["ram_cached"] = getattr(vm, "cached", None)                         # the page cache (Linux)
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"], s["disk_write_mb"] = self._disk_rates()
        s["disk_total"], s["disk_used"], s["disk_free"] = self._disk_capacity()
        try:
            s["sensors"] = read_sensors()
        except Exception:  # noqa: BLE001 - a sensors failure must never take the server down
            s["sensors"] = []
        try:
            freqs = _cpu_freqs()
        except Exception:  # noqa: BLE001 - telemetry must never take the server down
            freqs = None
        s["cpu_freqs"] = freqs["freqs"] if freqs else None
        s["cpu_governor"] = freqs["governor"] if freqs else None
        s["cpu_max_freq"] = freqs["max_freq"] if freqs else None
        s["cpu_freq_mean"] = round(sum(freqs["freqs"]) / len(freqs["freqs"]), 2) if freqs and freqs["freqs"] else None
        try:
            s["network"] = self._net_rates()
        except Exception:  # noqa: BLE001
            s["network"] = []
        s["swap_used"], s["swap_total"], loads = _swap_and_load()
        s["load_1m"], s["load_5m"], s["load_15m"] = loads
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001
                pass
        return s

    def record(self, s: dict) -> None:
        """Make sample `s` the current reading and add it to the history."""
        with self.lock:
            for g in s["gpus"]:                         # each reading carries its card's high-water mark
                if isinstance(g.get("mem_used"), int):
                    self.mem_peak[g["index"]] = max(self.mem_peak.get(g["index"], 0), g["mem_used"])
                if g["index"] in self.mem_peak:
                    g["mem_used_peak"] = self.mem_peak[g["index"]]
            self.now = s
            for k in SERIES:
                self.hist[k].append(_r2(s.get(k)))
            if "slot_tok_s" in s:
                self.slot_hist.append([_r2(v) for v in s.get("slot_tok_s") or []])
            for g in s["gpus"]:
                h = self.gpu_hist.get(g["index"])
                if h:
                    for k in GPU_SERIES:
                        h[k].append(_r2(g.get(k)))
            for iface in s.get("network") or []:
                self.net_hist.setdefault(iface["name"], collections.deque(maxlen=HISTORY)) \
                    .append((iface.get("rx_mb"), iface.get("tx_mb")))

    def _loop(self):
        while not self._stopped.is_set():
            self.record(self.sample())
            if self.tick:
                try:
                    self.tick()
                except Exception:  # noqa: BLE001 - telemetry must never take the server down
                    pass
            self._stopped.wait(1.0)

    def current(self):
        """The latest readings and machine details, without the chart history."""
        with self.lock:
            return self.now.copy(), self.static.copy()

    def snapshot(self):
        with self.lock:
            now = {k: v for k, v in self.now.items() if k not in SERIES and k != "slot_tok_s"}
            now["disk_read_mb"] = self.now.get("disk_read_mb")
            now["disk_write_mb"] = self.now.get("disk_write_mb")
            now["ram_used"] = self.now.get("ram_used")
            hist = {k: list(v) for k, v in self.hist.items()}
            now["disk_hist"] = hist.pop("disk_read_mb")             # the read rate's last 60 s, beside its reading
            now["disk_write_hist"] = hist.pop("disk_write_mb")      # the write rate's last 60 s, beside its reading
            now["ram_hist"] = hist.pop("ram_used")                  # RAM used over the last 60 s, beside its reading
            now["cpu_freq_hist"] = hist.pop("cpu_freq_mean")        # mean CPU clock over the last 60 s
            now["network_hist"] = {name: {"rx": [r[0] for r in dq], "tx": [r[1] for r in dq]}
                                   for name, dq in self.net_hist.items()}
            # one series per slot, oldest first; a sample from before a slot existed is None
            n = max((len(x) for x in self.slot_hist), default=0)
            hist["slot_tok_s"] = [[x[j] if j < len(x) else None for x in self.slot_hist] for j in range(n)]
            hist["gpus"] = [{"index": i, **{k: list(v) for k, v in h.items()}} for i, h in self.gpu_hist.items()]
            return {"now": now, "history": hist, "static": dict(self.static)}

"""Record hardware / OS / compiler / library versions (requirement 4 and 11). Usage: python bench/env_info.py [results_dir]"""
import json, os, platform, subprocess, sys
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: return f"n/a ({e})"
d = sys.argv[1] if len(sys.argv) > 1 else "results"; os.makedirs(d, exist_ok=True)
import numpy, scipy, pandas, matplotlib
info = {"cpu_model": sh("lscpu | grep 'Model name' | head -1 | cut -d: -f2").strip(), "logical_cpus": os.cpu_count(),
        "ram": sh("grep MemTotal /proc/meminfo"), "cache": sh("lscpu | grep -E '^L[123]' | tr '\\n' ';'"),
        "os": platform.platform(), "gxx": sh("g++ --version | head -1"), "cxxflags": "-std=c++17 -O3 -march=native -DNDEBUG",
        "opencv": sh("pkg-config --modversion opencv4"), "python": sys.version.split()[0],
        "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__, "matplotlib": matplotlib.__version__,
        "git_commit": sh("git rev-parse HEAD 2>/dev/null") or "not a git repo", "cpu_governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null") or "n/a",
        "environment_note": "Google Colab VM (shared, virtualised CPU: expect extra timing noise)" if os.path.exists("/content") else ""}
json.dump(info, open(os.path.join(d, "env.json"), "w"), indent=1); print(json.dumps(info, indent=1))
sh("pip freeze > " + os.path.join(d, "pip_freeze.txt"))

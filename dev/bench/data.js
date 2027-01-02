window.BENCHMARK_DATA = {
  "lastUpdate": 1798891214300,
  "repoUrl": "https://github.com/rechefe/ipu-emulator",
  "entries": {
    "Times and memory (smaller is better)": [
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792496721297,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.858933,
            "unit": "s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006589,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.911025,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.262956,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.044776,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.058478,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.148049,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.179706,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.292446,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.921875,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 241.984375,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=34.666 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 301,
            "unit": "s",
            "extra": "ci run 39259698583; whole job 321 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792583377591,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.889154,
            "unit": "s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006633,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.940439,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.264406,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045376,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.058478,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.146741,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.179322,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.296011,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.511719,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 241.8125,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=36.059 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 301,
            "unit": "s",
            "extra": "ci run 39259698583; whole job 321 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792669522502,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.841559,
            "unit": "s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006416,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.917035,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.262218,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.044607,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.058478,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.140149,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.172765,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.287062,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.8125,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 242.148438,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=34.557 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 301,
            "unit": "s",
            "extra": "ci run 39259698583; whole job 321 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792755734097,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.757635,
            "unit": "s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006455,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.813862,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.232015,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045905,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.058478,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.128089,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.167623,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.271841,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.410156,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 240.492188,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=29.467 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 301,
            "unit": "s",
            "extra": "ci run 39259698583; whole job 321 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4dba5355a3d5f3e975909726048e69bf1a251ac4",
          "message": "Merge pull request #263 from rechefe/claude/cool-pascal-xbj444\n\nOperational AaQ: NX8 quantization, row metadata and the spec's AaQ instructions",
          "timestamp": "2026-10-24T07:31:45Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4dba5355a3d5f3e975909726048e69bf1a251ac4"
        },
        "date": 1792841163271,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.635886,
            "unit": "s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005307,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.691851,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.176867,
            "unit": "s",
            "extra": "files=132 words=8282"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.032321,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.058478,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.114282,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.136245,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.229368,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.484375,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 241.679688,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=20.085 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1907,
            "unit": "s",
            "extra": "ci run 40074498836; whole job 1931 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794311708873,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.463968,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.004123,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.499266,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.147969,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.019812,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.092614,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.107058,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.18372,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.03125,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.210938,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=17.809 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6852,
            "unit": "s",
            "extra": "nightly run 42795124590; whole job 6889 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794396525106,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.933587,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006636,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.946718,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.322972,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045433,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.153832,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.183302,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.299263,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.824219,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.109375,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=38.917 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6735,
            "unit": "s",
            "extra": "nightly run 42995956842; whole job 6782 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794484180460,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.895985,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006403,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.927241,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.319608,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045245,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.148676,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.179545,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.293336,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.867188,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.253906,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.250 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6617,
            "unit": "s",
            "extra": "nightly run 43195666023; whole job 6661 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794568037099,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.927144,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006723,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.97238,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.332722,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046065,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.156944,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.189085,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.308176,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.851562,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.0625,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.329 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4972,
            "unit": "s",
            "extra": "nightly run 43403151835; whole job 5034 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794655049382,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.663882,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005316,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.688906,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.222332,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.023939,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.10762,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.123215,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.20995,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.355469,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.238281,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=24.817 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7856,
            "unit": "s",
            "extra": "nightly run 43578698426; whole job 7891 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794742062472,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.673298,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005582,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.738013,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.219199,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.027897,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.119973,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.138633,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.235164,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.035156,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.3125,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=23.064 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6648,
            "unit": "s",
            "extra": "nightly run 43699834909; whole job 6686 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794830877516,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.510716,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.004553,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.530997,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.160022,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.020167,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.095633,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.108702,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.180929,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.152344,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.429688,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=18.976 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7968,
            "unit": "s",
            "extra": "nightly run 43843603755; whole job 8025 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794920896551,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.689808,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005869,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.7315,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.219339,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.0281,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.125639,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.148749,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.243571,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.128906,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.308594,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=22.753 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8194,
            "unit": "s",
            "extra": "nightly run 44068223131; whole job 8227 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795001651623,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.796037,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006652,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.829855,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.284188,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046724,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.130522,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.166876,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.26724,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.039062,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.15625,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=33.526 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4366,
            "unit": "s",
            "extra": "nightly run 44283989569; whole job 4406 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795092377738,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.706364,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005555,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.732096,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.215884,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028139,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.123758,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.139161,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.235254,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.152344,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.386719,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=22.961 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8121,
            "unit": "s",
            "extra": "nightly run 44505858343; whole job 8159 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795174555887,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.825987,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.00687,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.876986,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.288561,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.039508,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.13662,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.167144,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.274327,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.066406,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.277344,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=32.288 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5035,
            "unit": "s",
            "extra": "nightly run 44716561959; whole job 5097 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795263014299,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.665951,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005498,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.720418,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.217661,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.027958,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.117023,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.136344,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.227602,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.074219,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.257812,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=22.863 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7882,
            "unit": "s",
            "extra": "nightly run 44891859166; whole job 7924 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795348405852,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.838765,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006732,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.873189,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.294348,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.037607,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.138421,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.167879,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.28036,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.054688,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.105469,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=32.629 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7024,
            "unit": "s",
            "extra": "nightly run 45009651549; whole job 7057 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795436346382,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.908616,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006359,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.938823,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.320227,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045397,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.150185,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.179648,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.294343,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.863281,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.992188,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.201 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4803,
            "unit": "s",
            "extra": "nightly run 45160060499; whole job 4951 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795528919664,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.971589,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006851,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.947815,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.327106,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046155,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.157641,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.186859,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.302294,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.703125,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.238281,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.035 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4910,
            "unit": "s",
            "extra": "nightly run 45395000305; whole job 4963 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795612844686,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.894954,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006317,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.917958,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.318089,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045322,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.148986,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.179624,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.300163,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.894531,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.183594,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=38.997 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6662,
            "unit": "s",
            "extra": "nightly run 45604288682; whole job 6704 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795697868556,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.654099,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.004863,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.663083,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.219247,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.022978,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.100395,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.114537,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.197124,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.363281,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.253906,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=24.631 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6855,
            "unit": "s",
            "extra": "nightly run 45806495035; whole job 6896 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795781864283,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.93685,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.00687,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.966005,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.326226,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045507,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.161027,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.189491,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.311611,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.929688,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.3125,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.414 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4502,
            "unit": "s",
            "extra": "nightly run 45986544078; whole job 4533 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795867120952,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.921251,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006594,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.952456,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.323866,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046236,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.152277,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.183221,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.299292,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.875,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.960938,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.591 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4762,
            "unit": "s",
            "extra": "nightly run 46135859035; whole job 4797 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795955695262,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.68509,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005039,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.665543,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.221616,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.023513,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.101022,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.113561,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.197064,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.265625,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.3125,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=24.800 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6976,
            "unit": "s",
            "extra": "nightly run 46253059785; whole job 7013 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1796047356916,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.9466,
            "unit": "s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006682,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.951504,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.324539,
            "unit": "s",
            "extra": "files=132 words=8266"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046039,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.154558,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.184768,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.299878,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 234.648438,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.121094,
            "unit": "MB",
            "extra": "default case; cycles=179281 run=39.042 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7824,
            "unit": "s",
            "extra": "nightly run 46412575511; whole job 7863 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 228,
            "unit": "s",
            "extra": "ci run 42634927582; whole job 245 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796160759985,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.981444,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.007133,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.994154,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.33901,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046112,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.155586,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.188486,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.315424,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.371094,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.765625,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=40.065 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7139,
            "unit": "s",
            "extra": "nightly run 46726815348; whole job 7181 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796266136920,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.453172,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.003854,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.473284,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.149625,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.019734,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.086635,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.100785,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.175814,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.566406,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.957031,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=18.051 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7644,
            "unit": "s",
            "extra": "nightly run 47004984535; whole job 7680 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796362784825,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.691781,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005569,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.738623,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.221164,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028865,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.119061,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.138266,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.238176,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.894531,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 245.039062,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.405 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8320,
            "unit": "s",
            "extra": "nightly run 47258074353; whole job 8356 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796473176551,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.656787,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005097,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.687657,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.226888,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.025839,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0.125,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.106473,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.120995,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.213149,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.640625,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.753906,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=24.913 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5070,
            "unit": "s",
            "extra": "nightly run 47511506802; whole job 5115 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796558298733,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.699728,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005672,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.73807,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.219853,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.029351,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.121758,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.142062,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.241416,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.640625,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.722656,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.235 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5059,
            "unit": "s",
            "extra": "nightly run 47638813507; whole job 5098 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796648688774,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.962339,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.008295,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.065656,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.35714,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.046443,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.16164,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.191104,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.324951,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.503906,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.539062,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=40.530 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 4616,
            "unit": "s",
            "extra": "nightly run 47812895815; whole job 4648 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796743122397,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.492837,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.00408,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.476837,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.148724,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.019697,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.088893,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.099461,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.175776,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.013 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.792969,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.65625,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=17.822 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 6787,
            "unit": "s",
            "extra": "nightly run 48069490623; whole job 6829 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796837139891,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.679919,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005386,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.729855,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.218937,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028439,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.117862,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.137735,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.234984,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.601562,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.898438,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.452 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8502,
            "unit": "s",
            "extra": "nightly run 48330820258; whole job 8543 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796927105648,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.828006,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006832,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.873987,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.294286,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.037714,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.136686,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.164957,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.28227,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.018 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.742188,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 243.503906,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=32.461 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5020,
            "unit": "s",
            "extra": "nightly run 48599172125; whole job 5073 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 1262,
            "unit": "s",
            "extra": "ci run 46499758618; whole job 1282 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1cac45af6f2e079077348df29a57e10be7e6e89e",
          "message": "Merge pull request #303 from rechefe/wip/quirky-tesla-l3g6ya\n\nUpdate the Getting Started guide for table IDs, kernel start and --tables",
          "timestamp": "2026-12-10T19:47:43Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/1cac45af6f2e079077348df29a57e10be7e6e89e"
        },
        "date": 1797021612283,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.95372,
            "unit": "s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006556,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.963648,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.333133,
            "unit": "s",
            "extra": "files=132 words=8286"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045628,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.152449,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.183599,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.309389,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.269531,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.675781,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=39.541 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8167,
            "unit": "s",
            "extra": "nightly run 48846046430; whole job 8202 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 188,
            "unit": "s",
            "extra": "ci run 48632360007; whole job 208 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797103803420,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.729714,
            "unit": "s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005441,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.749414,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.250081,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.031304,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.112524,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.135735,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.237759,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.570312,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.035156,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=27.872 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8871,
            "unit": "s",
            "extra": "nightly run 49000842300; whole job 8906 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 872,
            "unit": "s",
            "extra": "ci run 48990308768; whole job 895 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797184086995,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.738918,
            "unit": "s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005721,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.768714,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.224202,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.029395,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.120494,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.139069,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.239397,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.632812,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.867188,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.327 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5809,
            "unit": "s",
            "extra": "nightly run 49132083966; whole job 5840 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 872,
            "unit": "s",
            "extra": "ci run 48990308768; whole job 895 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797278628406,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.701182,
            "unit": "s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005519,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.743192,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.221128,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.0285,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.118761,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.13847,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.237919,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.503906,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.839844,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.321 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8586,
            "unit": "s",
            "extra": "nightly run 49349989915; whole job 8620 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 872,
            "unit": "s",
            "extra": "ci run 48990308768; whole job 895 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797378671514,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.708097,
            "unit": "s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005432,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.745875,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.222705,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028814,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.119242,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.138782,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.238092,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.617188,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.886719,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.783 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 7237,
            "unit": "s",
            "extra": "nightly run 49655542870; whole job 7272 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 872,
            "unit": "s",
            "extra": "ci run 48990308768; whole job 895 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797433178746,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 0.535003,
            "unit": "s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005007,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/parse_s",
            "value": 0.556242,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.167379,
            "unit": "s",
            "extra": "files=136 words=8404"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.021129,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.097366,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.109028,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.185933,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 235.648438,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 244.835938,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=19.015 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5009,
            "unit": "s",
            "extra": "nightly run 49808730989; whole job 5059 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 872,
            "unit": "s",
            "extra": "ci run 48990308768; whole job 895 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c",
          "message": "softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm (#321)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-17T06:12:57Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c"
        },
        "date": 1797502408333,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.847045,
            "unit": "s",
            "extra": "files=158 words=10754"
          },
          {
            "name": "assemble/render_s",
            "value": 0.008207,
            "unit": "s",
            "extra": "files=161 words=10780"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.604565,
            "unit": "s",
            "extra": "files=161 words=10780"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.542463,
            "unit": "s",
            "extra": "files=161 words=10780"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.033773,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.156372,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.187313,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.3226,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 236.277344,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 245.664062,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=39.443 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 5778,
            "unit": "s",
            "extra": "nightly run 50011128083; whole job 5814 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 769,
            "unit": "s",
            "extra": "ci run 49990045280; whole job 785 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c",
          "message": "softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm (#321)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-17T06:12:57Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c"
        },
        "date": 1797591016573,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.297508,
            "unit": "s",
            "extra": "files=158 words=10754"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006468,
            "unit": "s",
            "extra": "files=161 words=10780"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.195337,
            "unit": "s",
            "extra": "files=161 words=10780"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.355359,
            "unit": "s",
            "extra": "files=161 words=10780"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028448,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.118961,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.136894,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.236437,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.016 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 236.402344,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 245.785156,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.238 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 8485,
            "unit": "s",
            "extra": "nightly run 50256583202; whole job 8529 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 769,
            "unit": "s",
            "extra": "ci run 49990045280; whole job 785 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f8f350e05b51d2a75ab7092f15c50f8200f60268",
          "message": "tools/pai_mapping and the physical-AI docs (#326)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: token-major convolutions (conv1d, conv2d, transposed, depthwise)\n\nTwelve new convolution folder kernels in the token-major layout: conv1d_tm and\nconv1d_tm_c64, conv1x1_tm_c64, conv2d_tm and its c3 / c64 / c64b / agg variants,\nconv_transpose1d_tm, conv_transpose2d_tm, dwconv2d_tm and dwconv2d_tm_c64.\nFour family chain tests: C_in split, the ResNet C=64 block, an MBConv\npointwise pair and a DP3 residual block, and a routing test over the\nconv2d / dwconv2d query vocabulary (x_p64 / y_p64 name the layouts, so a\npixel-major query never reaches a P64 kernel). One Pixels64 transform in the\nfamily pack.py. convolutions uses linear, normalize, elementwise and pooling\n(FAMILY_DEPS; the pooling edge is first read by PR 8's stem + pool chain).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: channel-major convolutions and layout converters; maxpool2d_cm_cps\n\nEleven new convolution folder kernels in the channel-major layout (cm_decimate,\ncm_phase_split, cm_tm_convert, cm_tm_convert_bf, conv2d_cm_cps / s1 / s2 /\nsmallcout, dwconv2d_cm, pwconv2d_cm, se_cm) and pooling's maxpool2d_cm_cps,\nwhich pools the cm stem straight into conv2d_cm_cps's layout. Three chain tests: MBConv in cm, ResNet-50\nlayer 1 in cps, and the ResNet-50 stem + pool.\n\nThe channel-major plane helpers (cm_plane, geometry, pixel_index,\nmask_bits) are a new shared module, ipu_kernels.pack.cm_plane (tested in\nsrc/ipu-kernels/test/test_pack.py), so pooling and convolutions share them\nwith no pooling -> convolutions edge. kernels/test_families.py also flags a\npath join onto another family's folder. kernels/defs.bzl only rewords the\n`uses` docstring (same-family `uses` also cover pack and test modules\nloaded by path).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: token-major and head-dim attention kernels, GQA, chains\n\nNine new attention folder kernels: attn_scores_tm / attn_v_tm / attn_softmax_tm\n(token-major), attn_scores_hd / attn_v_hd / attn_decode_hd / attn_merge_tm\n(head-dim tiles, key chunks, decode, merge) and gqa_scores / gqa_attn_v. Seven\nfamily chain tests (GQA, token-major, models, KV tiles, key chunks, KV cache,\nSmolVLA layer).\ntest_routing.py: the chain-op check no longer demands that every attention\nkernel be a chain op (the family now has any-shape kernels). attention uses\nlinear, elementwise and normalize next to softmax (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: dot, frames and window attention kernels\n\nSix new attention folder kernels built on the head-dim kernels of the previous\nPR: attn_scores_dot / attn_v_dot (a wide head of 512, Cosmos' mid-block\nspatial attention), attn_scores_frames / attn_v_frames (per-pixel temporal\nattention over a few frames, Cosmos) and attn_scores_win / attn_v_win (Hiera\nand Swin window attention). Two family chain tests: the Cosmos chain and the\nwindow chain.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* tools/pai_mapping and the physical-AI docs\n\ntools/pai_mapping prices the physical-AI workloads (VLAs, policies, world\nmodels, perception, 3-D / driving) layer by layer from the kernels' own cost\nformulas, with tests that pin every model total, hold the docs to them and keep\nevery layer at or under 128 MACs a cycle. docs/content/kernels/\nphysical-ai/ holds the kernel catalogue, five model pages, the DP3 and SmolVLA\nguides and the open items, linked from the kernels index and the mkdocs nav.\nAdds the pai_mapping ruff target to //tools:lint.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-18T17:08:56Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/f8f350e05b51d2a75ab7092f15c50f8200f60268"
        },
        "date": 1797676635335,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.144896,
            "unit": "s",
            "extra": "files=197 words=14390"
          },
          {
            "name": "assemble/render_s",
            "value": 0.008234,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.795418,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.52833,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028331,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.120322,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.141212,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.239383,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.40625,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.734375,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.050 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9132,
            "unit": "s",
            "extra": "nightly run 50462845063; whole job 9174 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 2406,
            "unit": "s",
            "extra": "ci run 50346019016; whole job 2438 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f8f350e05b51d2a75ab7092f15c50f8200f60268",
          "message": "tools/pai_mapping and the physical-AI docs (#326)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: token-major convolutions (conv1d, conv2d, transposed, depthwise)\n\nTwelve new convolution folder kernels in the token-major layout: conv1d_tm and\nconv1d_tm_c64, conv1x1_tm_c64, conv2d_tm and its c3 / c64 / c64b / agg variants,\nconv_transpose1d_tm, conv_transpose2d_tm, dwconv2d_tm and dwconv2d_tm_c64.\nFour family chain tests: C_in split, the ResNet C=64 block, an MBConv\npointwise pair and a DP3 residual block, and a routing test over the\nconv2d / dwconv2d query vocabulary (x_p64 / y_p64 name the layouts, so a\npixel-major query never reaches a P64 kernel). One Pixels64 transform in the\nfamily pack.py. convolutions uses linear, normalize, elementwise and pooling\n(FAMILY_DEPS; the pooling edge is first read by PR 8's stem + pool chain).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: channel-major convolutions and layout converters; maxpool2d_cm_cps\n\nEleven new convolution folder kernels in the channel-major layout (cm_decimate,\ncm_phase_split, cm_tm_convert, cm_tm_convert_bf, conv2d_cm_cps / s1 / s2 /\nsmallcout, dwconv2d_cm, pwconv2d_cm, se_cm) and pooling's maxpool2d_cm_cps,\nwhich pools the cm stem straight into conv2d_cm_cps's layout. Three chain tests: MBConv in cm, ResNet-50\nlayer 1 in cps, and the ResNet-50 stem + pool.\n\nThe channel-major plane helpers (cm_plane, geometry, pixel_index,\nmask_bits) are a new shared module, ipu_kernels.pack.cm_plane (tested in\nsrc/ipu-kernels/test/test_pack.py), so pooling and convolutions share them\nwith no pooling -> convolutions edge. kernels/test_families.py also flags a\npath join onto another family's folder. kernels/defs.bzl only rewords the\n`uses` docstring (same-family `uses` also cover pack and test modules\nloaded by path).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: token-major and head-dim attention kernels, GQA, chains\n\nNine new attention folder kernels: attn_scores_tm / attn_v_tm / attn_softmax_tm\n(token-major), attn_scores_hd / attn_v_hd / attn_decode_hd / attn_merge_tm\n(head-dim tiles, key chunks, decode, merge) and gqa_scores / gqa_attn_v. Seven\nfamily chain tests (GQA, token-major, models, KV tiles, key chunks, KV cache,\nSmolVLA layer).\ntest_routing.py: the chain-op check no longer demands that every attention\nkernel be a chain op (the family now has any-shape kernels). attention uses\nlinear, elementwise and normalize next to softmax (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: dot, frames and window attention kernels\n\nSix new attention folder kernels built on the head-dim kernels of the previous\nPR: attn_scores_dot / attn_v_dot (a wide head of 512, Cosmos' mid-block\nspatial attention), attn_scores_frames / attn_v_frames (per-pixel temporal\nattention over a few frames, Cosmos) and attn_scores_win / attn_v_win (Hiera\nand Swin window attention). Two family chain tests: the Cosmos chain and the\nwindow chain.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* tools/pai_mapping and the physical-AI docs\n\ntools/pai_mapping prices the physical-AI workloads (VLAs, policies, world\nmodels, perception, 3-D / driving) layer by layer from the kernels' own cost\nformulas, with tests that pin every model total, hold the docs to them and keep\nevery layer at or under 128 MACs a cycle. docs/content/kernels/\nphysical-ai/ holds the kernel catalogue, five model pages, the DP3 and SmolVLA\nguides and the open items, linked from the kernels index and the mkdocs nav.\nAdds the pai_mapping ruff target to //tools:lint.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-18T17:08:56Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/f8f350e05b51d2a75ab7092f15c50f8200f60268"
        },
        "date": 1797764130855,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.93829,
            "unit": "s",
            "extra": "files=197 words=14390"
          },
          {
            "name": "assemble/render_s",
            "value": 0.009523,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.413115,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.799905,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.044896,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.156956,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.184027,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.312198,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.136719,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.15625,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=40.656 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9082,
            "unit": "s",
            "extra": "nightly run 50601054413; whole job 9131 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 2406,
            "unit": "s",
            "extra": "ci run 50346019016; whole job 2438 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f8f350e05b51d2a75ab7092f15c50f8200f60268",
          "message": "tools/pai_mapping and the physical-AI docs (#326)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: token-major convolutions (conv1d, conv2d, transposed, depthwise)\n\nTwelve new convolution folder kernels in the token-major layout: conv1d_tm and\nconv1d_tm_c64, conv1x1_tm_c64, conv2d_tm and its c3 / c64 / c64b / agg variants,\nconv_transpose1d_tm, conv_transpose2d_tm, dwconv2d_tm and dwconv2d_tm_c64.\nFour family chain tests: C_in split, the ResNet C=64 block, an MBConv\npointwise pair and a DP3 residual block, and a routing test over the\nconv2d / dwconv2d query vocabulary (x_p64 / y_p64 name the layouts, so a\npixel-major query never reaches a P64 kernel). One Pixels64 transform in the\nfamily pack.py. convolutions uses linear, normalize, elementwise and pooling\n(FAMILY_DEPS; the pooling edge is first read by PR 8's stem + pool chain).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: channel-major convolutions and layout converters; maxpool2d_cm_cps\n\nEleven new convolution folder kernels in the channel-major layout (cm_decimate,\ncm_phase_split, cm_tm_convert, cm_tm_convert_bf, conv2d_cm_cps / s1 / s2 /\nsmallcout, dwconv2d_cm, pwconv2d_cm, se_cm) and pooling's maxpool2d_cm_cps,\nwhich pools the cm stem straight into conv2d_cm_cps's layout. Three chain tests: MBConv in cm, ResNet-50\nlayer 1 in cps, and the ResNet-50 stem + pool.\n\nThe channel-major plane helpers (cm_plane, geometry, pixel_index,\nmask_bits) are a new shared module, ipu_kernels.pack.cm_plane (tested in\nsrc/ipu-kernels/test/test_pack.py), so pooling and convolutions share them\nwith no pooling -> convolutions edge. kernels/test_families.py also flags a\npath join onto another family's folder. kernels/defs.bzl only rewords the\n`uses` docstring (same-family `uses` also cover pack and test modules\nloaded by path).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: token-major and head-dim attention kernels, GQA, chains\n\nNine new attention folder kernels: attn_scores_tm / attn_v_tm / attn_softmax_tm\n(token-major), attn_scores_hd / attn_v_hd / attn_decode_hd / attn_merge_tm\n(head-dim tiles, key chunks, decode, merge) and gqa_scores / gqa_attn_v. Seven\nfamily chain tests (GQA, token-major, models, KV tiles, key chunks, KV cache,\nSmolVLA layer).\ntest_routing.py: the chain-op check no longer demands that every attention\nkernel be a chain op (the family now has any-shape kernels). attention uses\nlinear, elementwise and normalize next to softmax (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: dot, frames and window attention kernels\n\nSix new attention folder kernels built on the head-dim kernels of the previous\nPR: attn_scores_dot / attn_v_dot (a wide head of 512, Cosmos' mid-block\nspatial attention), attn_scores_frames / attn_v_frames (per-pixel temporal\nattention over a few frames, Cosmos) and attn_scores_win / attn_v_win (Hiera\nand Swin window attention). Two family chain tests: the Cosmos chain and the\nwindow chain.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* tools/pai_mapping and the physical-AI docs\n\ntools/pai_mapping prices the physical-AI workloads (VLAs, policies, world\nmodels, perception, 3-D / driving) layer by layer from the kernels' own cost\nformulas, with tests that pin every model total, hold the docs to them and keep\nevery layer at or under 128 MACs a cycle. docs/content/kernels/\nphysical-ai/ holds the kernel catalogue, five model pages, the DP3 and SmolVLA\nguides and the open items, linked from the kernels index and the mkdocs nav.\nAdds the pai_mapping ruff target to //tools:lint.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-18T17:08:56Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/f8f350e05b51d2a75ab7092f15c50f8200f60268"
        },
        "date": 1797858367433,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 3.022774,
            "unit": "s",
            "extra": "files=197 words=14390"
          },
          {
            "name": "assemble/render_s",
            "value": 0.010101,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.42658,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.812426,
            "unit": "s",
            "extra": "files=200 words=14416"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045538,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.158473,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.185714,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.312796,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.021 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 236.984375,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.398438,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=40.392 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 14198,
            "unit": "s",
            "extra": "nightly run 50766039673; whole job 14232 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 2406,
            "unit": "s",
            "extra": "ci run 50346019016; whole job 2438 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1797939748922,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.589063,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.009694,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.103809,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.694887,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.036856,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.132049,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.158532,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.274271,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.453125,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 245.535156,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=31.736 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9158,
            "unit": "s",
            "extra": "nightly run 51017880044; whole job 9191 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798025716793,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.935005,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.008397,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.528376,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.439952,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.023992,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.102314,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.128406,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.219504,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.441406,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.71875,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=19.062 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9563,
            "unit": "s",
            "extra": "nightly run 51291171834; whole job 9613 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798117329930,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 3.1071,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.010225,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.449497,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.812262,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045189,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.157988,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.186751,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.324384,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.022 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.03125,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.539062,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=39.743 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798204244872,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.393803,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006028,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.162121,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.352091,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.020562,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.086411,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.104047,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.177508,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.386719,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.695312,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=17.759 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798288424343,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.926297,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.009421,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.362774,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.803756,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.045872,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.152977,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.184641,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.308085,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.144531,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.445312,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=39.060 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 13413,
            "unit": "s",
            "extra": "nightly run 51923653164; whole job 13448 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798376295399,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.984432,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.007522,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.70472,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.524634,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.022655,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.099093,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.11496,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.203934,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.484375,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 245.660156,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.966 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 14255,
            "unit": "s",
            "extra": "nightly run 52084609991; whole job 14290 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798465820923,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.558792,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.010161,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.032616,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.581772,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.029429,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.122357,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.147066,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.249351,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.382812,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.59375,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.338 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 13890,
            "unit": "s",
            "extra": "nightly run 52270513010; whole job 13946 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798547363316,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.176537,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.008671,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.835028,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.542198,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.028748,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.120518,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.137947,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.236619,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.017 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.234375,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.453125,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=23.273 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9757,
            "unit": "s",
            "extra": "nightly run 52493611972; whole job 9804 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798636535390,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 2.888404,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.009302,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 2.407061,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.801915,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.04655,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.151337,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.181628,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.303881,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.020 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.089844,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.503906,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=39.914 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 13342,
            "unit": "s",
            "extra": "nightly run 52721308851; whole job 13377 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 3570,
            "unit": "s",
            "extra": "ci run 50984452238; whole job 3592 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7fee3ba4f72415bd23b3d04c6a651b1ae444e689",
          "message": "Merge pull request #388 from rechefe/mult-row-qf\n\nUpdate ARCH documentation to include `qf` in R0, R1, and R_CYCLIC des…",
          "timestamp": "2026-12-30T20:38:04Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7fee3ba4f72415bd23b3d04c6a651b1ae444e689"
        },
        "date": 1798718751217,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.349083,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005796,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.168854,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.357792,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.019761,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.085116,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.10052,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.17422,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.433594,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.613281,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=17.607 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9016,
            "unit": "s",
            "extra": "nightly run 52940358896; whole job 9048 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 472,
            "unit": "s",
            "extra": "ci run 52835366850; whole job 490 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7fee3ba4f72415bd23b3d04c6a651b1ae444e689",
          "message": "Merge pull request #388 from rechefe/mult-row-qf\n\nUpdate ARCH documentation to include `qf` in R0, R1, and R_CYCLIC des…",
          "timestamp": "2026-12-30T20:38:04Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7fee3ba4f72415bd23b3d04c6a651b1ae444e689"
        },
        "date": 1798806838359,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.349498,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.005879,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.188297,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.353799,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.019526,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.087267,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.101214,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.178288,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.012 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.609375,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.582031,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=17.898 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9446,
            "unit": "s",
            "extra": "nightly run 53122025690; whole job 9478 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 472,
            "unit": "s",
            "extra": "ci run 52835366850; whole job 490 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7fee3ba4f72415bd23b3d04c6a651b1ae444e689",
          "message": "Merge pull request #388 from rechefe/mult-row-qf\n\nUpdate ARCH documentation to include `qf` in R0, R1, and R_CYCLIC des…",
          "timestamp": "2026-12-30T20:38:04Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7fee3ba4f72415bd23b3d04c6a651b1ae444e689"
        },
        "date": 1798891210706,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "assemble/all_kernels",
            "value": 1.661578,
            "unit": "s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "assemble/render_s",
            "value": 0.006717,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/parse_s",
            "value": 1.339382,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "assemble/encode_s",
            "value": 0.385247,
            "unit": "s",
            "extra": "files=209 words=14592"
          },
          {
            "name": "emulator/ipu_state_construct_ms",
            "value": 0.020619,
            "unit": "ms",
            "extra": "IpuState(), mean of 20"
          },
          {
            "name": "emulator/ipu_state_tracemalloc_peak_mb",
            "value": 0.06123,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "emulator/ipu_state_rss_delta_mb",
            "value": 0,
            "unit": "MB",
            "extra": "the first IpuState() in a fresh interpreter"
          },
          {
            "name": "import/ipu_as",
            "value": 0.09476,
            "unit": "s",
            "extra": "import ipu_as.lark_tree; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_emu",
            "value": 0.111352,
            "unit": "s",
            "extra": "import ipu_emu; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "import/ipu_harness",
            "value": 0.194904,
            "unit": "s",
            "extra": "import ipu_harness.runner; best of 5; interpreter startup 0.014 s"
          },
          {
            "name": "kernel/identity/peak_rss_mb",
            "value": 237.34375,
            "unit": "MB",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/peak_rss_mb",
            "value": 246.558594,
            "unit": "MB",
            "extra": "default case; cycles=179282 run=19.888 s"
          },
          {
            "name": "ci/full_suite_wall_s",
            "value": 9578,
            "unit": "s",
            "extra": "nightly run 53277246716; whole job 9664 s"
          },
          {
            "name": "ci/default_tier_wall_s",
            "value": 472,
            "unit": "s",
            "extra": "ci run 52835366850; whole job 490 s"
          }
        ]
      }
    ],
    "Rates (bigger is better)": [
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792496724113,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9611.927385,
            "unit": "words/s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5026.566441,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 15.355 s"
          },
          {
            "name": "emulator/faithful/fully_connected.int8/cycles_per_s",
            "value": 9262.045936,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.289 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8719.836897,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.307 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7508.860455,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5171.643525,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=34.666 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792583380706,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9285.231098,
            "unit": "words/s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4988.962558,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 15.471 s"
          },
          {
            "name": "emulator/faithful/fully_connected.int8/cycles_per_s",
            "value": 9292.919868,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.288 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8502.212369,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.315 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7577.503373,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4971.913711,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=36.059 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792669525516,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9810.363406,
            "unit": "words/s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5218.94965,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 14.789 s"
          },
          {
            "name": "emulator/faithful/fully_connected.int8/cycles_per_s",
            "value": 9587.708492,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.279 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8753.638059,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.305 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7559.005822,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5187.977,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=34.557 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "c5c04f7cc1ee37599b165d287ec50178ef4b130d",
          "message": "Merge pull request #251 from yarden-carmi/master\n\nIPU vscode extension - leftovers settings",
          "timestamp": "2026-10-19T13:23:08Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/c5c04f7cc1ee37599b165d287ec50178ef4b130d"
        },
        "date": 1792755737106,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 10897.061535,
            "unit": "words/s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 6084.327495,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 12.686 s"
          },
          {
            "name": "emulator/faithful/fully_connected.int8/cycles_per_s",
            "value": 11186.320828,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.239 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10211.891829,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.262 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 8149.658409,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 6084.111897,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=29.467 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4dba5355a3d5f3e975909726048e69bf1a251ac4",
          "message": "Merge pull request #263 from rechefe/claude/cool-pascal-xbj444\n\nOperational AaQ: NX8 quantization, row metadata and the spec's AaQ instructions",
          "timestamp": "2026-10-24T07:31:45Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4dba5355a3d5f3e975909726048e69bf1a251ac4"
        },
        "date": 1792841166507,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12983.466772,
            "unit": "words/s",
            "extra": "files=129 words=8256"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 8951.17081,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 8.623 s"
          },
          {
            "name": "emulator/faithful/fully_connected.int8/cycles_per_s",
            "value": 16245.97559,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.165 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14971.719631,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.179 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10513.595316,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 8926.194689,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=20.085 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794311711423,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 17759.852894,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 10169.39663,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 7.590 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14449.563911,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.185 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 14066.966642,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.190 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 12740.486042,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 10066.949387,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=17.809 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794396527647,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8826.17557,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4651.065444,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.595 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6630.287021,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.403 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6435.83352,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.415 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6808.379754,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4606.730111,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=38.917 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794484183059,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9196.582152,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4620.936216,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.703 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6775.251602,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.395 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6534.333463,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.409 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7263.520081,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4567.685457,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.250 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794568039718,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8887.510126,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4507.758993,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 17.123 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6573.577144,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.407 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6385.045564,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.419 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6829.821734,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4558.503122,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.329 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794655051873,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12411.843376,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7272.369607,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 10.613 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10699.09024,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.250 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10283.536918,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.260 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10777.617804,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7224.114867,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=24.817 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794742065321,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12238.257371,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7869.620405,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 9.808 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11094.986545,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.241 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10701.338084,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.250 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9786.510159,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7773.270096,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=23.064 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794830881074,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 16134.201879,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 9570.885513,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 8.065 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14028.978434,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.191 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 13237.850313,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.202 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 12670.048824,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 9447.90421,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=18.976 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1794920899243,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11945.357741,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7902.660681,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 9.767 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11012.204438,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.243 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10527.503268,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.254 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9687.851719,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7879.395285,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=22.753 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795001654676,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 10351.283597,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5443.154623,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 14.180 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 7838.737115,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.341 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 7562.229043,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.354 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 8098.014557,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5347.594868,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=33.526 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795092381200,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11665.365849,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7874.946053,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 9.801 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11007.536985,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.243 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10500.031321,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.255 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10186.234323,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7808.18442,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=22.961 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795174558947,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9975.943605,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5576.457002,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 13.841 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8161.975945,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.328 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 7836.378664,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.341 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7992.500214,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5552.49304,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=32.288 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795263017955,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12373.284466,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7803.283512,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 9.891 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11132.755035,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.240 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10588.240512,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.253 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10383.664175,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7841.663609,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=22.863 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795348408588,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9823.962848,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5527.586195,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 13.964 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8171.630572,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.327 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 7834.032534,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.341 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 8167.018409,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5494.502372,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=32.629 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795436349587,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9068.73657,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4655.128385,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.581 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6634.232498,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.403 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6505.661218,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.411 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7170.239625,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4573.368941,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.201 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795528922949,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8480.952765,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4541.579311,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.995 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6702.48158,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.399 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6271.231131,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.426 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6975.263255,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4592.795653,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.035 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795612847398,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9207.179906,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4639.449241,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.637 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6847.254564,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.391 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6523.835526,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.410 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6979.934331,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4597.250468,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=38.997 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795697871505,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12597.479148,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7296.84996,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 10.578 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10783.940011,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.248 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10406.454352,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.257 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 11449.947229,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7278.736913,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=24.631 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795781867068,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8795.432016,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4495.761201,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 17.168 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6548.698051,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.408 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6380.510902,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.419 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6883.457796,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4548.69419,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.414 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795867123974,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8944.355394,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4649.741971,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.600 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6622.801217,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.404 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6328.471643,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.423 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7212.950046,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4528.270802,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.591 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1795955698103,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12027.610788,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7298.876366,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 10.575 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10585.44041,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.253 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10264.145284,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.261 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 11261.761088,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7229.016455,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=24.800 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4ebd3918f89cf709047a0ccdfec9499262296ca6",
          "message": "Merge pull request #296 from rechefe/crm-cache\n\nCrm cache",
          "timestamp": "2026-11-09T14:27:50Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4ebd3918f89cf709047a0ccdfec9499262296ca6"
        },
        "date": 1796047360195,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8704.835638,
            "unit": "words/s",
            "extra": "files=129 words=8240"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4542.306281,
            "unit": "cycles/s",
            "extra": "cycles=77185 best of 5: 16.992 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6511.108588,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.411 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6310.401623,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.424 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6880.454531,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4592.059124,
            "unit": "cycles/s",
            "extra": "default case; cycles=179281 run=39.042 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796160764139,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8416.169276,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4464.93803,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 17.287 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6611.560211,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.404 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6273.287277,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.426 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6904.53185,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4474.758898,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=40.065 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796266139870,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 18227.072838,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 9984.316427,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 7.731 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14721.36135,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.182 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 14023.290189,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.191 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 14534.051144,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 9932.085405,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=18.051 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796362788478,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11940.197173,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7644.749259,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.097 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10973.006887,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.244 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10387.791928,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.257 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10143.851752,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7659.899116,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.405 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796473179550,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12576.377379,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7170.799226,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.764 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10661.016854,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.251 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10233.747167,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.261 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10738.892669,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7196.454246,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=24.913 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796558301924,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11804.591818,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7647.185638,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.093 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10996.920254,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.243 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10366.012022,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.258 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10276.218714,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7715.928905,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.235 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796648691858,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8583.255103,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4478.491686,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 17.235 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6708.853665,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.399 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6295.64967,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.425 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6605.979733,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4423.391282,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=40.530 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796743125579,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 16760.096766,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 9969.554543,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 7.742 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14618.80842,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.183 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 14032.872702,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.191 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 14164.589194,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 10059.408614,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=17.822 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796837144432,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 12148.508051,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7701.11261,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.023 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11098.414481,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.241 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10428.683597,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.256 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10288.918895,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7644.697321,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.452 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7cefae4644f674e3be95fce5e31e8f36a9da4364",
          "message": "Merge pull request #295 from rechefe/kernels/inputs-off-cr0\n\nKernels read their inputs through their own CR, not CR0",
          "timestamp": "2026-11-30T19:51:11Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7cefae4644f674e3be95fce5e31e8f36a9da4364"
        },
        "date": 1796927109004,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 9975.776978,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5653.87379,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 13.652 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8126.410256,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.329 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 7789.35689,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.343 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 8465.127906,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5523.074386,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=32.461 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "1cac45af6f2e079077348df29a57e10be7e6e89e",
          "message": "Merge pull request #303 from rechefe/wip/quirky-tesla-l3g6ya\n\nUpdate the Getting Started guide for table IDs, kernel start and --tables",
          "timestamp": "2026-12-10T19:47:43Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/1cac45af6f2e079077348df29a57e10be7e6e89e"
        },
        "date": 1797021614781,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8660.823982,
            "unit": "words/s",
            "extra": "files=129 words=8260"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4479.20134,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 17.232 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6537.243187,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.409 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6307.003227,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.424 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7105.754951,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4534.116448,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=39.541 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797103806473,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11481.206057,
            "unit": "words/s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 6464.503252,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 11.940 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 9621.063235,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.278 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 9300.597535,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.288 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 10199.728687,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 6432.313448,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=27.872 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797184089810,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11338.204895,
            "unit": "words/s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7732.844981,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 9.982 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10887.695961,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.246 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10488.528186,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.255 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9659.502536,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7685.649627,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.327 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797278631448,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11948.38753,
            "unit": "words/s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7741.458151,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 9.970 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10787.132195,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.248 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10463.743853,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.256 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7796.427035,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7687.470378,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.321 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797378674167,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 11831.717385,
            "unit": "words/s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7659.243426,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.077 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11159.668002,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.240 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10516.805456,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.254 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9839.785145,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7538.129441,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.783 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "44633d6c8a080ed67c18012f938e8cf25fc144ea",
          "message": "Merge pull request #317 from rechefe/pr/02-pooling-tm-kernels\n\npooling: token-major pooling kernels (global_avgpool_tm, maxpool2d_tm, maxpool2d_tm_ct, maxpool_points)",
          "timestamp": "2026-12-12T15:15:36Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/44633d6c8a080ed67c18012f938e8cf25fc144ea"
        },
        "date": 1797433181878,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 15659.722463,
            "unit": "words/s",
            "extra": "files=133 words=8378"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 9324.083021,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 8.278 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 13577.887367,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.197 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 13698.771685,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.195 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 11836.989338,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 9428.543256,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=19.015 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c",
          "message": "softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm (#321)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-17T06:12:57Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c"
        },
        "date": 1797502410864,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 5822.273986,
            "unit": "words/s",
            "extra": "files=158 words=10754"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4467.666499,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 17.277 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6621.054026,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.404 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6370.958053,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.420 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 5220.734176,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4545.308765,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=39.443 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c",
          "message": "softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm (#321)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-17T06:12:57Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/25aa68d4ac3fc043724f5bd72b507e5e6f4f7c2c"
        },
        "date": 1797591019673,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8288.197116,
            "unit": "words/s",
            "extra": "files=158 words=10754"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7568.438714,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.198 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10879.683348,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.246 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10583.844482,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.253 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 8256.479272,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7715.113759,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.238 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f8f350e05b51d2a75ab7092f15c50f8200f60268",
          "message": "tools/pai_mapping and the physical-AI docs (#326)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: token-major convolutions (conv1d, conv2d, transposed, depthwise)\n\nTwelve new convolution folder kernels in the token-major layout: conv1d_tm and\nconv1d_tm_c64, conv1x1_tm_c64, conv2d_tm and its c3 / c64 / c64b / agg variants,\nconv_transpose1d_tm, conv_transpose2d_tm, dwconv2d_tm and dwconv2d_tm_c64.\nFour family chain tests: C_in split, the ResNet C=64 block, an MBConv\npointwise pair and a DP3 residual block, and a routing test over the\nconv2d / dwconv2d query vocabulary (x_p64 / y_p64 name the layouts, so a\npixel-major query never reaches a P64 kernel). One Pixels64 transform in the\nfamily pack.py. convolutions uses linear, normalize, elementwise and pooling\n(FAMILY_DEPS; the pooling edge is first read by PR 8's stem + pool chain).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: channel-major convolutions and layout converters; maxpool2d_cm_cps\n\nEleven new convolution folder kernels in the channel-major layout (cm_decimate,\ncm_phase_split, cm_tm_convert, cm_tm_convert_bf, conv2d_cm_cps / s1 / s2 /\nsmallcout, dwconv2d_cm, pwconv2d_cm, se_cm) and pooling's maxpool2d_cm_cps,\nwhich pools the cm stem straight into conv2d_cm_cps's layout. Three chain tests: MBConv in cm, ResNet-50\nlayer 1 in cps, and the ResNet-50 stem + pool.\n\nThe channel-major plane helpers (cm_plane, geometry, pixel_index,\nmask_bits) are a new shared module, ipu_kernels.pack.cm_plane (tested in\nsrc/ipu-kernels/test/test_pack.py), so pooling and convolutions share them\nwith no pooling -> convolutions edge. kernels/test_families.py also flags a\npath join onto another family's folder. kernels/defs.bzl only rewords the\n`uses` docstring (same-family `uses` also cover pack and test modules\nloaded by path).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: token-major and head-dim attention kernels, GQA, chains\n\nNine new attention folder kernels: attn_scores_tm / attn_v_tm / attn_softmax_tm\n(token-major), attn_scores_hd / attn_v_hd / attn_decode_hd / attn_merge_tm\n(head-dim tiles, key chunks, decode, merge) and gqa_scores / gqa_attn_v. Seven\nfamily chain tests (GQA, token-major, models, KV tiles, key chunks, KV cache,\nSmolVLA layer).\ntest_routing.py: the chain-op check no longer demands that every attention\nkernel be a chain op (the family now has any-shape kernels). attention uses\nlinear, elementwise and normalize next to softmax (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: dot, frames and window attention kernels\n\nSix new attention folder kernels built on the head-dim kernels of the previous\nPR: attn_scores_dot / attn_v_dot (a wide head of 512, Cosmos' mid-block\nspatial attention), attn_scores_frames / attn_v_frames (per-pixel temporal\nattention over a few frames, Cosmos) and attn_scores_win / attn_v_win (Hiera\nand Swin window attention). Two family chain tests: the Cosmos chain and the\nwindow chain.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* tools/pai_mapping and the physical-AI docs\n\ntools/pai_mapping prices the physical-AI workloads (VLAs, policies, world\nmodels, perception, 3-D / driving) layer by layer from the kernels' own cost\nformulas, with tests that pin every model total, hold the docs to them and keep\nevery layer at or under 128 MACs a cycle. docs/content/kernels/\nphysical-ai/ holds the kernel catalogue, five model pages, the DP3 and SmolVLA\nguides and the open items, linked from the kernels index and the mkdocs nav.\nAdds the pai_mapping ruff target to //tools:lint.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-18T17:08:56Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/f8f350e05b51d2a75ab7092f15c50f8200f60268"
        },
        "date": 1797676638357,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 6708.950936,
            "unit": "words/s",
            "extra": "files=197 words=14390"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7819.57173,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 9.871 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10784.952737,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.248 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10470.468701,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.255 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9449.226803,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7778.030268,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.050 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f8f350e05b51d2a75ab7092f15c50f8200f60268",
          "message": "tools/pai_mapping and the physical-AI docs (#326)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: token-major convolutions (conv1d, conv2d, transposed, depthwise)\n\nTwelve new convolution folder kernels in the token-major layout: conv1d_tm and\nconv1d_tm_c64, conv1x1_tm_c64, conv2d_tm and its c3 / c64 / c64b / agg variants,\nconv_transpose1d_tm, conv_transpose2d_tm, dwconv2d_tm and dwconv2d_tm_c64.\nFour family chain tests: C_in split, the ResNet C=64 block, an MBConv\npointwise pair and a DP3 residual block, and a routing test over the\nconv2d / dwconv2d query vocabulary (x_p64 / y_p64 name the layouts, so a\npixel-major query never reaches a P64 kernel). One Pixels64 transform in the\nfamily pack.py. convolutions uses linear, normalize, elementwise and pooling\n(FAMILY_DEPS; the pooling edge is first read by PR 8's stem + pool chain).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: channel-major convolutions and layout converters; maxpool2d_cm_cps\n\nEleven new convolution folder kernels in the channel-major layout (cm_decimate,\ncm_phase_split, cm_tm_convert, cm_tm_convert_bf, conv2d_cm_cps / s1 / s2 /\nsmallcout, dwconv2d_cm, pwconv2d_cm, se_cm) and pooling's maxpool2d_cm_cps,\nwhich pools the cm stem straight into conv2d_cm_cps's layout. Three chain tests: MBConv in cm, ResNet-50\nlayer 1 in cps, and the ResNet-50 stem + pool.\n\nThe channel-major plane helpers (cm_plane, geometry, pixel_index,\nmask_bits) are a new shared module, ipu_kernels.pack.cm_plane (tested in\nsrc/ipu-kernels/test/test_pack.py), so pooling and convolutions share them\nwith no pooling -> convolutions edge. kernels/test_families.py also flags a\npath join onto another family's folder. kernels/defs.bzl only rewords the\n`uses` docstring (same-family `uses` also cover pack and test modules\nloaded by path).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: token-major and head-dim attention kernels, GQA, chains\n\nNine new attention folder kernels: attn_scores_tm / attn_v_tm / attn_softmax_tm\n(token-major), attn_scores_hd / attn_v_hd / attn_decode_hd / attn_merge_tm\n(head-dim tiles, key chunks, decode, merge) and gqa_scores / gqa_attn_v. Seven\nfamily chain tests (GQA, token-major, models, KV tiles, key chunks, KV cache,\nSmolVLA layer).\ntest_routing.py: the chain-op check no longer demands that every attention\nkernel be a chain op (the family now has any-shape kernels). attention uses\nlinear, elementwise and normalize next to softmax (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: dot, frames and window attention kernels\n\nSix new attention folder kernels built on the head-dim kernels of the previous\nPR: attn_scores_dot / attn_v_dot (a wide head of 512, Cosmos' mid-block\nspatial attention), attn_scores_frames / attn_v_frames (per-pixel temporal\nattention over a few frames, Cosmos) and attn_scores_win / attn_v_win (Hiera\nand Swin window attention). Two family chain tests: the Cosmos chain and the\nwindow chain.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* tools/pai_mapping and the physical-AI docs\n\ntools/pai_mapping prices the physical-AI workloads (VLAs, policies, world\nmodels, perception, 3-D / driving) layer by layer from the kernels' own cost\nformulas, with tests that pin every model total, hold the docs to them and keep\nevery layer at or under 128 MACs a cycle. docs/content/kernels/\nphysical-ai/ holds the kernel catalogue, five model pages, the DP3 and SmolVLA\nguides and the open items, linked from the kernels index and the mkdocs nav.\nAdds the pai_mapping ruff target to //tools:lint.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-18T17:08:56Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/f8f350e05b51d2a75ab7092f15c50f8200f60268"
        },
        "date": 1797764134248,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 4897.407065,
            "unit": "words/s",
            "extra": "files=197 words=14390"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4438.871755,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 17.389 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6465.724788,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.414 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6327.985664,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.423 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6578.234557,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4409.682088,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=40.656 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "David Sheinenzon",
            "username": "DavidShenzi",
            "email": "157813140+DavidShenzi@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f8f350e05b51d2a75ab7092f15c50f8200f60268",
          "message": "tools/pai_mapping and the physical-AI docs (#326)\n\n* normalize: RMSNorm, row LayerNorm and GroupNorm kernels (rmsnorm*, layernorm_rows, groupnorm_*)\n\nSeven new normalize folder kernels: rmsnorm, rmsnorm_rows, rmsnorm_heads_tm,\nlayernorm_rows, groupnorm_cm, groupnorm_mish and groupnorm_mish_tm (the last two\nand groupnorm_cm use mish). One family chain test: DP3's obs_encoder projection\n(linear's gemv_act into layernorm_rows). normalize uses linear (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* elementwise: RoPE, SwiGLU, gated residual, RNN cell and selective scan kernels\n\nSeven new elementwise folder kernels: rope, rope_tm, swiglu_gate,\ngated_residual_rows, channel_scale_rows, rnn_cell_tm and selective_scan_tm.\nTwo family chain tests: recurrent cells (gemm_tm -> layernorm_rows -> cell) and\nsqueeze-and-excite (global_avgpool_tm -> gemm_tm -> channel scale).\nelementwise uses linear, normalize and pooling (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* softmax and sampling: softmax_groups_tm, spatial_softmax_tm, deform_attn_tm, resize_bilinear_tm\n\nFour new folder kernels: grouped softmax and spatial soft-argmax softmax in the\ntoken-major layout (softmax), deformable-attention sampling and bilinear resize\n(sampling). No cross-family use. test_alias_profile_kernels (nightly) exempts\nsoftmax_groups_tm from its log2(e)-row check: the kernel multiplies by a scale\nin a CR and reads no such row.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: token-major convolutions (conv1d, conv2d, transposed, depthwise)\n\nTwelve new convolution folder kernels in the token-major layout: conv1d_tm and\nconv1d_tm_c64, conv1x1_tm_c64, conv2d_tm and its c3 / c64 / c64b / agg variants,\nconv_transpose1d_tm, conv_transpose2d_tm, dwconv2d_tm and dwconv2d_tm_c64.\nFour family chain tests: C_in split, the ResNet C=64 block, an MBConv\npointwise pair and a DP3 residual block, and a routing test over the\nconv2d / dwconv2d query vocabulary (x_p64 / y_p64 name the layouts, so a\npixel-major query never reaches a P64 kernel). One Pixels64 transform in the\nfamily pack.py. convolutions uses linear, normalize, elementwise and pooling\n(FAMILY_DEPS; the pooling edge is first read by PR 8's stem + pool chain).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* convolutions: channel-major convolutions and layout converters; maxpool2d_cm_cps\n\nEleven new convolution folder kernels in the channel-major layout (cm_decimate,\ncm_phase_split, cm_tm_convert, cm_tm_convert_bf, conv2d_cm_cps / s1 / s2 /\nsmallcout, dwconv2d_cm, pwconv2d_cm, se_cm) and pooling's maxpool2d_cm_cps,\nwhich pools the cm stem straight into conv2d_cm_cps's layout. Three chain tests: MBConv in cm, ResNet-50\nlayer 1 in cps, and the ResNet-50 stem + pool.\n\nThe channel-major plane helpers (cm_plane, geometry, pixel_index,\nmask_bits) are a new shared module, ipu_kernels.pack.cm_plane (tested in\nsrc/ipu-kernels/test/test_pack.py), so pooling and convolutions share them\nwith no pooling -> convolutions edge. kernels/test_families.py also flags a\npath join onto another family's folder. kernels/defs.bzl only rewords the\n`uses` docstring (same-family `uses` also cover pack and test modules\nloaded by path).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: token-major and head-dim attention kernels, GQA, chains\n\nNine new attention folder kernels: attn_scores_tm / attn_v_tm / attn_softmax_tm\n(token-major), attn_scores_hd / attn_v_hd / attn_decode_hd / attn_merge_tm\n(head-dim tiles, key chunks, decode, merge) and gqa_scores / gqa_attn_v. Seven\nfamily chain tests (GQA, token-major, models, KV tiles, key chunks, KV cache,\nSmolVLA layer).\ntest_routing.py: the chain-op check no longer demands that every attention\nkernel be a chain op (the family now has any-shape kernels). attention uses\nlinear, elementwise and normalize next to softmax (FAMILY_DEPS).\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* attention: dot, frames and window attention kernels\n\nSix new attention folder kernels built on the head-dim kernels of the previous\nPR: attn_scores_dot / attn_v_dot (a wide head of 512, Cosmos' mid-block\nspatial attention), attn_scores_frames / attn_v_frames (per-pixel temporal\nattention over a few frames, Cosmos) and attn_scores_win / attn_v_win (Hiera\nand Swin window attention). Two family chain tests: the Cosmos chain and the\nwindow chain.\n\nBaseline: src/ipu-as/test/baselines/format/kernels.json gains the editor\nformat recording of this PR's new .asm files (test_every_kernel_is_recorded);\nno existing entry changes.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* tools/pai_mapping and the physical-AI docs\n\ntools/pai_mapping prices the physical-AI workloads (VLAs, policies, world\nmodels, perception, 3-D / driving) layer by layer from the kernels' own cost\nformulas, with tests that pin every model total, hold the docs to them and keep\nevery layer at or under 128 MACs a cycle. docs/content/kernels/\nphysical-ai/ holds the kernel catalogue, five model pages, the DP3 and SmolVLA\nguides and the open items, linked from the kernels index and the mkdocs nav.\nAdds the pai_mapping ruff target to //tools:lint.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: david_sh <david_sh@users.noreply.github.com>\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-18T17:08:56Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/f8f350e05b51d2a75ab7092f15c50f8200f60268"
        },
        "date": 1797858370807,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 4760.528106,
            "unit": "words/s",
            "extra": "files=197 words=14390"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4545.146996,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 16.982 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6504.020492,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.411 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6206.0169,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.431 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6734.350854,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4438.601563,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=40.392 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1797939752159,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 5625.973734,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 5694.543492,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 13.554 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 8362.350727,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.320 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 7987.196995,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.335 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 8234.235919,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 5649.221661,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=31.736 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798025720075,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 7527.629832,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 9374.056661,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 8.234 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 13540.376047,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.197 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 13028.009538,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.205 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9920.999663,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 9405.336125,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=19.062 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798117332701,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 4687.972682,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4512.679487,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 17.104 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6616.723683,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.404 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6300.8614,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.424 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6818.28391,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4510.982406,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=39.743 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798204247395,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 10450.541296,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 10222.063667,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 7.551 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14592.965916,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.183 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 14238.986175,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.188 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 12769.972236,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 10095.1268,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=17.759 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798288427161,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 4977.621458,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4601.060938,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 16.776 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6560.02012,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.408 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6314.559747,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.423 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 6546.609549,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.003 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4589.902527,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=39.060 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798376298464,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 7340.135808,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7611.935822,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.140 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11165.197367,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.239 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10573.801076,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.253 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 11313.22596,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7480.660641,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.966 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798465823981,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 5692.528969,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7691.423848,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 10.035 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 10896.525978,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.245 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10286.809205,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.260 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9498.151213,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7681.884496,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.338 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798547366804,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 6692.282232,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 7826.10151,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 9.863 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 11049.779417,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.242 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 10358.977303,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.258 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 9943.701104,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 7703.429595,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=23.273 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "4feef7916a236a393eed286b94865fcfadc5790d",
          "message": "Merge pull request #337 from rechefe/nx8-table-rows\n\nLet NX8 tables reach past row 16383 (API 2.3.0)",
          "timestamp": "2026-12-22T05:49:28Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/4feef7916a236a393eed286b94865fcfadc5790d"
        },
        "date": 1798636538094,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 5042.923816,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 4556.167039,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 16.941 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 6523.419832,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.410 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 6250.686342,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.428 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 7154.240803,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.002 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 4491.682986,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=39.914 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7fee3ba4f72415bd23b3d04c6a651b1ae444e689",
          "message": "Merge pull request #388 from rechefe/mult-row-qf\n\nUpdate ARCH documentation to include `qf` in R0, R1, and R_CYCLIC des…",
          "timestamp": "2026-12-30T20:38:04Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7fee3ba4f72415bd23b3d04c6a651b1ae444e689"
        },
        "date": 1798718754116,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 10796.964231,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 10287.574049,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 7.503 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14745.481031,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.181 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 14018.430713,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.191 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 14696.156955,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 10182.602198,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=17.607 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7fee3ba4f72415bd23b3d04c6a651b1ae444e689",
          "message": "Merge pull request #388 from rechefe/mult-row-qf\n\nUpdate ARCH documentation to include `qf` in R0, R1, and R_CYCLIC des…",
          "timestamp": "2026-12-30T20:38:04Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7fee3ba4f72415bd23b3d04c6a651b1ae444e689"
        },
        "date": 1798806841486,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 10793.646537,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 10171.523428,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 7.588 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 14714.58436,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.182 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 13872.450372,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.193 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 14153.57461,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 10017.081405,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=17.898 s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Eyal Rechef",
            "username": "rechefe",
            "email": "103856782+rechefe@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "7fee3ba4f72415bd23b3d04c6a651b1ae444e689",
          "message": "Merge pull request #388 from rechefe/mult-row-qf\n\nUpdate ARCH documentation to include `qf` in R0, R1, and R_CYCLIC des…",
          "timestamp": "2026-12-30T20:38:04Z",
          "url": "https://github.com/rechefe/ipu-emulator/commit/7fee3ba4f72415bd23b3d04c6a651b1ae444e689"
        },
        "date": 1798891213851,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "assemble/words_per_s",
            "value": 8766.364945,
            "unit": "words/s",
            "extra": "files=206 words=14566"
          },
          {
            "name": "emulator/faithful/matmul_384x192_x128.default/cycles_per_s",
            "value": 9386.671453,
            "unit": "cycles/s",
            "extra": "cycles=77186 best of 5: 8.223 s"
          },
          {
            "name": "emulator/faithful/fully_connected.e4/cycles_per_s",
            "value": 13183.75468,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.203 s"
          },
          {
            "name": "emulator/faithful/fully_connected.dynamic/cycles_per_s",
            "value": 12647.070077,
            "unit": "cycles/s",
            "extra": "cycles=2674 best of 5: 0.211 s"
          },
          {
            "name": "kernel/identity/cycles_per_s",
            "value": 11777.861223,
            "unit": "cycles/s",
            "extra": "default case; cycles=17 run=0.001 s"
          },
          {
            "name": "kernel/matmul_720x240_x128/cycles_per_s",
            "value": 9014.59087,
            "unit": "cycles/s",
            "extra": "default case; cycles=179282 run=19.888 s"
          }
        ]
      }
    ]
  }
}
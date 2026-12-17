"""Master Chained Runner: Complete Study 3 (v3_cot), download bundle, then complete Studies 4 & 5 (v4_v5)."""

from __future__ import annotations

from scripts.run_colab_v3_cot import main as run_v3
from scripts.run_colab_v4_v5 import main as run_v45


def main() -> None:
    print("=== STAGE A: RESUMING & COMPLETING STUDY 3 (v3_cot) ===", flush=True)
    run_v3()
    print("\n=== STAGE B: RUNNING STUDIES 4 & 5 (CROSS-ARCH + REAL-WORLD MUIRBENCH) ===", flush=True)
    run_v45()
    print("\n=== ALL GPU STAGES (STUDIES 3, 4, 5) COMPLETE & SYNCED LOCALLY ===", flush=True)


if __name__ == "__main__":
    main()

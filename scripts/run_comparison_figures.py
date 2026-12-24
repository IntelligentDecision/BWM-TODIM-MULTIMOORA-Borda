"""Run the calculations and export Section 6.2 figures and their data."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "comparison"))
    from paper_comparison import main

    main()

"""Run Part B training/evaluation and export its trained models for the GUI."""

import sys
from pathlib import Path


def main():
    project_root = Path(__file__).resolve().parent.parent
    part_b_dir = project_root / "part_b_images"
    if not (part_b_dir / "output" / "prepared").exists():
        raise FileNotFoundError(
            "Prepared Part B data was not found. Run Part B preprocessing first."
        )

    if str(part_b_dir) not in sys.path:
        sys.path.insert(0, str(part_b_dir))

    from Models.Training_part_b_models import main as train_evaluate_and_save

    train_evaluate_and_save()


if __name__ == "__main__":
    main()

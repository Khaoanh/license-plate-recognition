from pathlib import Path


def test_submission_guide_covers_commands_data_and_privacy():
    root = Path(__file__).resolve().parents[1]
    text = (root / 'docs' / 'huong-dan-nop.md').read_text(encoding='utf-8')
    for required in (
        'yolo_plate_detector.pt', 'best_char_cnn.keras', 'class_indices.json',
        'app.detailed:app', 'evaluate_vnlp.py', '--manifest-in',
        'one_row', 'two_rows', 'two_rows_label_xe_may',
        'debug_bien_so/', 'Git', 'pytest',
    ):
        assert required in text

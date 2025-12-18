from pathlib import Path
#from utils.voc_parser import parse_voc_annotation
from src.utils.voc_parser import parse_voc_annotation

def load_dataset(annotations_dir, images_dir):
    annotations = sorted(Path(annotations_dir).glob("*.xml"))
    dataset = []

    for ann_path in annotations:
        ann = parse_voc_annotation(ann_path)
        img_path = Path(images_dir) / ann["filename"]

        dataset.append({
            "image_path": img_path,
            "annotation": ann
        })

    return dataset

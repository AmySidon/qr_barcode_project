import xml.etree.ElementTree as ET
from pathlib import Path

def parse_voc_annotation(xml_path):
    """
    Returns:
        {
            "filename": "image.jpg",
            "width": int,
            "height": int,
            "objects": [
                {
                    "label": "qr_code" or "barcode",
                    "bbox": [xmin, ymin, xmax, ymax]
                },
                ...
            ]
        }
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    result = {
        "filename": root.find("filename").text,
        "width": width,
        "height": height,
        "objects": []
    }

    for obj in root.iter("object"):
        label = obj.find("name").text

        bbox_tag = obj.find("bndbox")
        xmin = int(bbox_tag.find("xmin").text)
        ymin = int(bbox_tag.find("ymin").text)
        xmax = int(bbox_tag.find("xmax").text)
        ymax = int(bbox_tag.find("ymax").text)

        result["objects"].append({
            "label": label,
            "bbox": [xmin, ymin, xmax, ymax]
        })

    return result

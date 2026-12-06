from pathlib import Path
from odp_platform.data_pipeline import convert_data_to_yolo, ConvertOptions

classes = convert_data_to_yolo(
    input_dir= Path(r'D:\ODPlatform\data\raw\toy_voc\annotations'),
    output_labels_dir=Path(r'D:\ODPlatform\data') / 'voc_test_out',
    annotation_format='pascal_voc',
    options=ConvertOptions(),
)


print(classes)
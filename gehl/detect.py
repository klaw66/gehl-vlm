"""Pedestrian counting with RT-DETR (independent of the VLM that assigns grades)."""
import torch
from PIL import Image

DETECTOR_ID = "PekingU/rtdetr_r101vd_coco_o365"


def load_detector(model_id=DETECTOR_ID, device="cuda:0"):
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    proc = RTDetrImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(model_id).to(device).eval()
    person_id = [i for i, n in model.config.id2label.items() if n == "person"][0]
    return model, proc, person_id


@torch.inference_mode()
def count_people(model, proc, person_id, paths, threshold=0.5):
    images = [Image.open(p).convert("RGB") for p in paths]
    inputs = proc(images=images, return_tensors="pt").to(model.device)
    outputs = model(**inputs)
    sizes = torch.tensor([im.size[::-1] for im in images], device=model.device)
    res = proc.post_process_object_detection(outputs, target_sizes=sizes, threshold=threshold)
    return [int((r["labels"] == person_id).sum().item()) for r in res]

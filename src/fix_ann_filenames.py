"""Fix DsPCBSD+_coco_rfdetr ann json: add 'images/' prefix to file_name.

Root cause: yolo_to_coco_dataset() wrote file_name as bare basename ('0014089.jpg')
but rfdetr's build_roboflow_from_coco sets img_folder = root/valid (NOT root/valid/images).
torchvision CocoDetection joins self.root + file_name, so it looks for valid/0014089.jpg
instead of valid/images/0014089.jpg. Result: FileNotFoundError on val dataloader.

Fix: prepend 'images/' to every file_name in both train/valid ann jsons.
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.environ.get("PCBDIR", ".")
for split in ["train", "valid"]:
    p = os.path.join(ROOT, "DsPCBSD+_coco_rfdetr", split, "_annotations.coco.json")
    a = json.load(open(p, encoding="utf-8"))
    changed = 0
    for im in a["images"]:
        fn = im["file_name"]
        if not fn.startswith("images/"):
            im["file_name"] = "images/" + fn
            changed += 1
    json.dump(a, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"{split}: updated {changed}/{len(a['images'])} file_names")
print("done")

import cv2

CATEGORY_COLORS = {"Safety inspection": (220,38,38), "Potential reuse": (22,163,74), "Material recovery": (37,99,235), "Recycling": (8,145,178), "Manual inspection": (217,119,6), "Non-component marking": (128,128,128)}

def render_inspection(image, detections, mode, selected_id=None):
    """Render stored detections only; IDs are stable within an analysis."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(2.0, max(h, w) / 1800))
    thickness = max(2, min(8, round(max(h, w) / 650)))
    boxes = []
    for item in detections:
        x1, y1, x2, y2 = map(int, item["bbox"])
        x1, x2 = sorted((max(0, min(w-1, x1)), max(0, min(w-1, x2))))
        y1, y2 = sorted((max(0, min(h-1, y1)), max(0, min(h-1, y2))))
        color = CATEGORY_COLORS.get(item.get("category"), (34,197,94))
        line = thickness + 2 if item["_display_id"] == selected_id else thickness
        cv2.rectangle(canvas, (x1,y1), (x2,y2), (15,23,42), line+2)
        cv2.rectangle(canvas, (x1,y1), (x2,y2), color, line)
        boxes.append((item,x1,y1,x2,y2,color))
    if mode == "Bounding boxes only":
        return canvas
    used = []
    for item,x1,y1,x2,y2,color in boxes:
        label = f"#{item['_display_id']}"
        if mode != "Numbered boxes" or item["_display_id"] == selected_id:
            label += " " + item["class_name"]
            if mode == "Labels and confidence" or item["_display_id"] == selected_id:
                label += f" {item['confidence']:.0%} AI" if item.get("review_status", "unreviewed") in ("unreviewed", "restore") else " [reviewed]"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        bw,bh = tw+10, th+base+8
        if bw > w or bh > h:
            continue
        candidates = [(x1,y1-bh),(x1,y2+2),(x2+2,y1),(x1-bw-2,y1),(x1,y1)]
        def clamp(x,y):
            x,y = max(0,min(w-bw,x)), max(0,min(h-bh,y))
            return (x,y,x+bw,y+bh)
        def overlap(a,b):
            return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        r = min((clamp(x,y) for x,y in candidates), key=lambda r: sum(overlap(r,b) for b in used))
        used.append(r)
        a,b,c,d = r
        cv2.rectangle(canvas,(a,b),(c-1,d-1),(15,23,42),-1)
        cv2.rectangle(canvas,(a,b),(c-1,d-1),color,1)
        cv2.putText(canvas,label,(a+5,b+th+3),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),1,cv2.LINE_AA)
    return canvas



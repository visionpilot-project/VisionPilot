import cv2

from src.perception.sign_detection.detect_classify import detect_signs

default_threshold = 0.4

def process_frame(img, confidence_threshold=default_threshold, draw_detections=True, model=None):
    try:
        detections = detect_signs(img, model=model, confidence_threshold=confidence_threshold)

        result_img = img

        if draw_detections:
            result_img = img.copy()
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                label = f"{det['label']} ({det['confidence']:.2f})"
                cv2.rectangle(result_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(result_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return detections, result_img
    except Exception as e:
        print(f"Error processing sign frame: {e}")
        return [], img

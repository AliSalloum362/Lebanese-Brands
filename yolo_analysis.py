import os
import json
import cv2
from ultralytics import YOLO


class DetectedObject:
    """Base class representing a detected object."""

    def __init__(self, label, confidence, bbox, image_width, image_height, image):
        self.label = label
        self.confidence = confidence
        self.bbox = bbox

        x1, y1, x2, y2 = map(int, bbox)
        roi = image[max(0, y1):min(image_height, y2),
                    max(0, x1):min(image_width, x2)]

        self.color = self.get_dominant_color(roi)

        area = max(0, x2 - x1) * max(0, y2 - y1)
        ratio = area / (image_width * image_height)

        if ratio < 0.10:
            self.size = "small"
        elif ratio < 0.30:
            self.size = "medium"
        else:
            self.size = "large"

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        horizontal = (
            "left" if center_x < image_width / 3
            else "right" if center_x > 2 * image_width / 3
            else "center"
        )

        vertical = (
            "top" if center_y < image_height / 3
            else "bottom" if center_y > 2 * image_height / 3
            else "middle"
        )

        self.position = f"{vertical}-{horizontal}"

    def get_dominant_color(self, roi):
        """Estimate the dominant color inside the object's bounding box."""
        if roi.size == 0:
            return "unknown"

        average = roi.mean(axis=(0, 1))
        blue, green, red = average

        if max(red, green, blue) < 60:
            return "black"
        if min(red, green, blue) > 190:
            return "white"
        if red > green * 1.25 and red > blue * 1.25:
            return "red"
        if green > red * 1.2 and green > blue * 1.2:
            return "green"
        if blue > red * 1.2 and blue > green * 1.2:
            return "blue"
        if red > 130 and green > 100 and blue < 100:
            return "yellow"
        return "mixed"

    def __repr__(self):
        return (
            f"{self.label}: confidence={self.confidence:.2f}, "
            f"color={self.color}, size={self.size}, "
            f"position={self.position}"
        )

    def to_dict(self):
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": self.bbox,
            "color": self.color,
            "size": self.size,
            "position": self.position
        }


class Person(DetectedObject):
    """Represent a person."""


class Food(DetectedObject):
    """Represent a food item."""


class Animal(DetectedObject):
    """Represent an animal."""


class Vehicle(DetectedObject):
    """Represent a vehicle."""


class OtherObject(DetectedObject):
    """Represent another detected object."""


def get_object_class(label):
    if label == "person":
        return Person

    if label in [
        "banana", "apple", "sandwich", "pizza",
        "cake", "hot dog", "donut", "bowl"
    ]:
        return Food

    if label in ["dog", "cat", "bird", "horse", "sheep", "cow"]:
        return Animal

    if label in ["car", "bus", "truck", "motorcycle", "bicycle"]:
        return Vehicle

    return OtherObject


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, "data", "images")
    output_dir = os.path.join(base_dir, "outputs")
    annotated_dir = os.path.join(output_dir, "annotated")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(annotated_dir, exist_ok=True)

    selected_images = [
        "extra_1.jpg", "extra_3.jpg", "extra_4.jpg",
        "extra_5.jpg", "extra_6.jpg", "extra_9.jpg",
        "extra_14.jpg", "extra_16.jpg", "extra_20.jpg",
        "extra_21.jpg", "extra_22.jpg", "extra_23.jpg",
        "extra_25.jpg"
    ]

    model = YOLO("yolov8n.pt")
    all_results = []

    for filename in selected_images:
        image_path = os.path.join(image_dir, filename)

        if not os.path.exists(image_path):
            print(f"Missing image: {filename}")
            continue

        image = cv2.imread(image_path)

        if image is None:
            print(f"Cannot read: {filename}")
            continue

        height, width = image.shape[:2]
        results = model(image_path, conf=0.15, verbose=False)

        detected_objects = []

        for result in results:
            for box in result.boxes:
                label = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                bbox = [
                    round(float(v), 2)
                    for v in box.xyxy[0].tolist()
                ]

                object_class = get_object_class(label)

                obj = object_class(
                    label, confidence, bbox,
                    width, height, image
                )

                detected_objects.append(obj)

        detected_objects.sort(
            key=lambda obj: obj.confidence,
            reverse=True
        )
        detected_objects = detected_objects[:3]

        all_results.append({
            "image": filename,
            "objects": [
                obj.to_dict() for obj in detected_objects
            ]
        })

        annotated_image = results[0].plot()
        cv2.imwrite(
            os.path.join(annotated_dir, filename),
            annotated_image
        )

        print(f"\n{filename}")
        for obj in detected_objects:
            print(obj)

    json_path = os.path.join(output_dir, "image_objects.json")

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nYOLO analysis completed!")
    print(f"Images processed: {len(all_results)}")
    print(f"Results saved to: {json_path}")


if __name__ == "__main__":
    main()
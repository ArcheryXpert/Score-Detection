from pathlib import Path
import sys
from src.visualize_inference import visualize_by_class

if __name__ == "__main__":
    
    if len(sys.argv) > 2:
        action = sys.argv[1]
        image_path = sys.argv[2]
    else:
        image_path = input("Enter image path: ")
        action = input("Enter action (infer or score): ")
        
    image_path = Path(image_path)
    if action == "infer":
        visualize_by_class(image_path)
    elif action == "score":
        print("Scoring not implemented yet.")
    else:
        print("Invalid action.")
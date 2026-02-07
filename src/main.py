import os
import torch
import fitz  # PyMuPDF
import argparse
import re
from pathlib import Path
from PIL import Image
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

def run_lighton():
    # 1. Argument Configuration
    parser = argparse.ArgumentParser(description="OCR Tool for agents or local use")
    parser.add_argument("input", help="Name of the PDF file or image folder in /app/inputs")
    args = parser.parse_args()

    # 2. Path Definition and Configuration
    input_path = Path("/inputs") / args.input
    output_dir = Path("/markdowns")
    model_path = os.getenv("MODEL_PATH", "/app/knowledge/models/LightOnOCR")
    
    device = "cpu"
    dtype = torch.float32
    
    if not input_path.exists():
        print(f"❌ Error: '{args.input}' does not exist in /app/inputs")
        return

    # 3. Input Type Detection and Image Preparation
    images_to_process = []
    is_directory = input_path.is_dir()

    if is_directory:
        print(f"📂 Folder detected. Searching for images...")
        valid_extensions = {".png", ".jpg", ".jpeg", ".webp"}
        images_to_process = sorted([
            f for f in input_path.iterdir() 
            if f.suffix.lower() in valid_extensions
        ])
        if not images_to_process:
            print(f"⚠️ No valid images found in {input_path}")
            return
        total_items = len(images_to_process)
    else:
        if input_path.suffix.lower() != ".pdf":
            print(f"❌ Error: File must be a PDF or an image folder.")
            return
        print(f"📄 PDF file detected. Loading pages...")
        doc = fitz.open(input_path)
        total_items = len(doc)

    # 4. Resume Logic (Checkpoint)
    output_file = output_dir / f"{input_path.stem}_lighton.md"
    start_index = 0
    
    if output_file.exists():
        with output_file.open("r", encoding="utf-8") as f:
            content = f.read()
            # Look for "Page", "Image", or "File" labels for compatibility
            items_found = re.findall(r"## (?:Page|Image|File|Página|Imagen|Archivo) (\d+)", content)
            if items_found:
                start_index = int(items_found[-1])
                print(f"⏭️  Resuming from item {start_index + 1}...")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as f:
            f.write(f"# OCR: {input_path.name}\n\n")

    # 5. Model Loading
    print(f"🚀 Loading model...")
    try:
        model = LightOnOcrForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=dtype, local_files_only=True, trust_remote_code=True
        ).to(device)
        processor = LightOnOcrProcessor.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        )
    except Exception as e:
        print(f"🔥 Error during loading: {e}")
        return

    # 6. Unified Processing
    for i in range(start_index, total_items):
        item_label = ""
        if is_directory:
            img_path = images_to_process[i]
            img = Image.open(img_path).convert("RGB")
            item_label = f"Image {i + 1} ({img_path.name})"
        else:
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) 
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            item_label = f"Page {i + 1}"

        print(f"🔄 Processing {item_label}...")

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Convert this image to clean markdown text."}]}]

        text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[text_prompt], images=[img], return_tensors="pt").to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=2048)
        
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # 7. Safe Incremental Saving
        page_content = f"## {item_label}\n\n{generated_text}\n\n"
        
        with output_file.open("a", encoding="utf-8") as f:
            f.write(page_content)
            f.flush()
            os.fsync(f.fileno()) 
            
        print(f"✅ Saved: {item_label} ({i + 1}/{total_items})")

    print(f"✨ Process finished. Full result at: {output_file}")

if __name__ == "__main__":
    run_lighton()
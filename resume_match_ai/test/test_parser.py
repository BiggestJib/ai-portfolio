from utils.parser import extract_text

file_path = "/Users/bigjib/PROJECT FOLDER/resume_match_ai/assets/Attention.pdf"  # or .docx
text = extract_text(file_path)

print("\n--- Extracted Text ---\n")
print(text[:1000])  # print first 1000 chars
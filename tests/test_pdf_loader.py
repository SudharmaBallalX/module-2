
from src.pdf_loader import load_pdf


pdf_path = "data/uploaded_pdfs/sample.pdf"

documents = load_pdf(pdf_path)

print("Total extracted pages:", len(documents))

for index, document in enumerate(documents):

    print("\n-------------------------")
    print("Document:", index + 1)

    print("Metadata:", document.metadata)

    print("Extracted text:")
    print(document.page_content[:500])

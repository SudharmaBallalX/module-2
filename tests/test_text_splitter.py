
from src.pdf_loader import load_pdf
from src.text_splitter import split_documents


# Step 1: Load PDF
documents = load_pdf(
    "data/uploaded_pdfs/sample.pdf"
)

print("Original documents:", len(documents))


# Step 2: Split PDF text
chunks = split_documents(
    documents,
    chunk_size=500,
    chunk_overlap=100
)

print("Total chunks:", len(chunks))


# Step 3: Display chunks
for chunk in chunks[:5]:

    print("\n----------------------")

    print("Chunk ID:", chunk.metadata["chunk_id"])

    print("Source:", chunk.metadata["source"])

    print("Page:", chunk.metadata["page"])

    print("Characters:", len(chunk.page_content))

    print("Content:")
    print(chunk.page_content)

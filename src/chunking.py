
import re
import pandas as pd


def split_into_sentences(text):

    sentences = re.split(r'(?<=[.!?।])\s+', text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def create_chunks(text, chunk_size=1000, overlap=150):

    sentences = split_into_sentences(text)

    chunks = []
    current_sentences = []

    for sentence in sentences:

        current_text = " ".join(current_sentences)
        candidate = (current_text + " " + sentence).strip()

        if len(candidate) <= chunk_size:

            current_sentences.append(sentence)

        else:

            if current_sentences:
                chunks.append(" ".join(current_sentences))

            overlap_sentences = []
            overlap_length = 0

            for s in reversed(current_sentences):

                if overlap_length + len(s) <= overlap:

                    overlap_sentences.insert(0, s)
                    overlap_length += len(s)

                else:
                    break

            current_sentences = overlap_sentences + [sentence]

            while len(" ".join(current_sentences)) > chunk_size:

                long_text = " ".join(current_sentences)

                chunks.append(long_text[:chunk_size].strip())

                remaining_text = long_text[chunk_size - overlap:]

                current_sentences = [remaining_text.strip()]

    if current_sentences:

        final_chunk = " ".join(current_sentences).strip()

        if final_chunk:
            chunks.append(final_chunk)

    return chunks


def process_documents(df, chunk_size=1000, overlap=150):

    all_chunks = []

    for _, row in df.iterrows():

        text_chunks = create_chunks(
            row["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_index, chunk_text in enumerate(text_chunks):

            all_chunks.append({

                "document_id": row["document_id"],
                "page_number": row["page_number"],
                "extraction_method": row["extraction_method"],
                "chunk_id": f"{row['document_id']}_p{row['page_number']}_c{chunk_index}",
                "chunk_index": chunk_index,
                "chunk_text": chunk_text,
                "chunk_length": len(chunk_text)

            })

    return pd.DataFrame(all_chunks)

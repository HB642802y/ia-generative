
def chunk_text(text, chunk_size=200, overlap=40):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Parametres de chunking invalides")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end == len(words):
            break

    return chunks


def chunk_elements(elements):

    results = []

    for element in elements:

        if element["type"] != "texte":

            results.append(element)
            continue

        chunks = chunk_text(element["content"])

        for i, chunk in enumerate(chunks):

            new_element = element.copy()

            new_element["element_id"] = (
                f"{element['element_id']}_chunk_{i}"
            )

            new_element["content"] = chunk

            results.append(new_element)

    return results

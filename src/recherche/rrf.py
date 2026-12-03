
def reciprocal_rank_fusion(rankings, k=60, top_k=5):

    if k <= 0 or top_k <= 0:
        raise ValueError("Parametres RRF invalides.")

    results = {}

    for source, points in rankings.items():

        seen = set()

        for rank, point in enumerate(points, start=1):

            payload = point.payload or {}

            key = (
                payload["document_id"],
                payload["version"],
                payload["page"]
            )

            if key not in results:

                results[key] = {
                    "document_id": payload["document_id"],
                    "filename": payload["filename"],
                    "version": payload["version"],
                    "page": payload["page"],
                    "score_rrf": 0.0,
                    "sources": [],
                    "elements": {}
                }

            result = results[key]

            element_id = str(point.id)

            if element_id not in result["elements"]:

                result["elements"][element_id] = {
                    "id": element_id,
                    "type": payload.get("type"),
                    "element_id": payload.get("element_id"),
                    "content": payload.get("content"),
                    "object_key": payload.get("object_key"),
                    "score": float(point.score),
                    "source": source,
                    "sources": [],
                    "scores": {}
                }

            element = result["elements"][element_id]

            if source not in element["sources"]:
                element["sources"].append(source)

            element["scores"][source] = float(
                point.score
            )

            if key in seen:
                continue

            seen.add(key)

            result["score_rrf"] += 1.0 / (k + rank)

            result["sources"].append(source)

    for result in results.values():

        result["elements"] = list(
            result["elements"].values()
        )

    ordered = sorted(
        results.values(),
        key=lambda item: (
            -item["score_rrf"],
            item["document_id"],
            item["version"],
            item["page"]
        )
    )

    return ordered[:top_k]

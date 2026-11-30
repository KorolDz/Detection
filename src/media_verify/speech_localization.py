"""Find candidate time ranges from the existing speech window scores."""


def localize_speech(segments: list[dict], threshold: float) -> dict:
    """Merge the time spans of positive windows and retain their input indices."""
    windows = sorted(((index, row) for index, row in enumerate(segments)
                      if row["status"] == "ok" and row["raw_score"] is not None),
                     key=lambda item: item[1]["start_seconds"])
    regions = []
    for index, window in windows:
        score = window["raw_score"]
        if score < threshold:
            continue
        start, end = window["start_seconds"], window["end_seconds"]
        if regions and start <= regions[-1]["end_seconds"]:
            region = regions[-1]
            region["end_seconds"] = max(region["end_seconds"], end)
            region["peak_score"] = max(region["peak_score"], score)
            region["window_indices"].append(index)
        else:
            regions.append({"start_seconds": start, "end_seconds": end, "peak_score": score,
                            "window_indices": [index]})

    status = "insufficient_speech" if not windows else ("suspected_intervals" if regions else "no_signs_found")
    return {"method": "positive_window_union", "status": status, "threshold": threshold, "regions": regions}

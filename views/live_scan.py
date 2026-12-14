import hashlib

import av
import cv2
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import inspection
import ui
from common import load_settings, save_inspection
from inspection import LiveInspector


class LiveProcessor(VideoProcessorBase):

    def __init__(self, confidence):
        self.engine = LiveInspector(confidence)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        try:
            image = self.engine.process(image)
        except Exception as error:
            cv2.putText(image, f"Tracking error: {str(error)[:70]}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, inspection.RED, 2)
        return av.VideoFrame.from_ndarray(image, format="bgr24")


def png_bytes(image):
    from io import BytesIO
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def live_view(settings):
    st.markdown("#### Live tracking")
    st.caption(
        "Parts are tracked with a persistent ID. Each one is re-checked every few frames and its verdict "
        "follows the majority of recent checks, so labels stay steady instead of flickering."
    )
    confidence = st.slider("Detection confidence", 0.10, 0.95, float(settings["confidence"]), 0.05, key="live_conf")

    try:
        width, height = (int(v) for v in str(settings["camera_resolution"]).lower().split("x"))
    except ValueError:
        width, height = 1280, 720
    fps = int(settings["camera_fps"])

    context = webrtc_streamer(
        key="machineye_live",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: LiveProcessor(confidence),
        media_stream_constraints={
            "video": {"width": {"ideal": width}, "height": {"ideal": height},
                      "frameRate": {"ideal": fps, "max": fps}},
            "audio": False,
        },
        async_processing=True,
    )
    if context.state.playing:
        st.success("Live tracking is running.")
    else:
        st.info("Allow camera access, then press Start.")
    st.caption(f"Requested {width} x {height} at {fps} FPS. Live tracking is a preview and is not saved. "
               "Use an image inspection to create a record.")


def read_image(mode):
    if mode == "Upload Image":
        file = st.file_uploader("Upload component image", type=["jpg", "jpeg", "png"])
        if file:
            return Image.open(file).convert("RGB"), f"{file.name}-{file.size}"
    else:
        shot = st.camera_input("Capture component image")
        if shot:
            data = shot.getvalue()
            return Image.open(shot).convert("RGB"), hashlib.md5(data).hexdigest()
    return None, None


def show_result(data):
    ui.verdict_banner(data["result"], data["fault"])
    items = data["components"]

    if not items:
        st.info("No supported components were detected. Try lowering the detection confidence.")
    else:
        # one card per component type that was actually found
        found = sorted({i["Component"] for i in items})
        for col, name in zip(st.columns(len(found)), found):
            rows = [ui.explain(i) for i in items if i["Component"] == name]
            defects = [r for r in rows if r["Finding"] == "Defect"]
            if defects:
                text = " / ".join(sorted({r["Defect Type"] or "Defect" for r in defects}))
            elif all(r["Finding"] == "Clear" for r in rows):
                text = "Clear"
            else:
                text = "Not screened"
            col.metric(f"{name} x{len(rows)}", text)

        reasons = [i for i in items if inspection.verdict(i) == "defect"]
        if reasons:
            st.markdown("**Why it was rejected**")
            for i in reasons:
                st.markdown(f"- **{i['Component']} - {i['Defect Type'] or 'Defect'}:** {i['Reason']}")

        st.markdown("**Analysis by component**")
        st.dataframe(ui.analysis_table(items), hide_index=True, width="stretch")

    st.image(data["annotated"], caption="Annotated inspection image", width="stretch")
    st.caption("Green: clear. Red: defect, with the flagged area outlined. Grey: not screened. "
               "Findings are screening signals and need manual verification.")

    if data.get("saved_id"):
        st.success(f"Saved as {data['saved_id']}.")
        return
    if st.button("Save inspection record", type="primary"):
        try:
            counts = {}
            for item in items:
                counts[item["Component"]] = counts.get(item["Component"], 0) + 1
            data["saved_id"] = save_inspection(
                part=", ".join(sorted(counts)) if counts else "Unidentified",
                result=data["result"], fault=data["fault"],
                image=png_bytes(data["original"]), annotated_image=png_bytes(data["annotated"]),
                detected_components=counts,
                detection_details={"Components": items, "Component Confidence": data["confidence"]},
            )
            st.rerun()
        except Exception as error:
            st.error(f"Unable to save the inspection: {error}")


def show():
    ui.header("AI Inspection", "Identify parts, screen them for rust, scratches and breakage, and record the decision")
    settings = load_settings()

    try:
        inspection.component_model()
    except Exception as error:
        st.error(f"Unable to load the component detector: {error}")
        return

    mode = st.radio("Image source", ["Upload Image", "Camera Capture", "Live Tracking"], horizontal=True)
    if mode == "Live Tracking":
        live_view(settings)
        return

    image, signature = read_image(mode)
    confidence = st.slider("Detection confidence", 0.10, 0.95, float(settings["confidence"]), 0.05)

    if image is None:
        st.info("Upload or capture an image to begin.")
        return

    # a new image makes any earlier result stale
    if st.session_state.get("image_signature") != signature:
        st.session_state["image_signature"] = signature
        st.session_state.pop("inspection_result", None)

    left, right = st.columns(2)
    left.image(image, caption="Original image", width="stretch")

    if st.button("Run AI inspection", type="primary"):
        with st.spinner("Detecting and screening components..."):
            try:
                items = inspection.screen(image, inspection.detect(image, confidence))
                result, fault = inspection.decide(items)
                st.session_state["inspection_result"] = {
                    "original": image.copy(), "annotated": inspection.annotate(image, items),
                    "components": items, "result": result, "fault": fault, "confidence": confidence,
                }
            except Exception as error:
                st.error(f"Inspection failed: {error}")
                return

    data = st.session_state.get("inspection_result")
    if data:
        st.divider()
        show_result(data)

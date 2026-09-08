import base64

from comfy_api.latest import io

from .base import Model
from ..settings.base import Resolutions, Sizes
from ..settings.video import VideoSettings, reference_image_input

# Veo (text/image-to-video, polled via avideo_generation) and Omni Flash
# (text-to-video only so far, via litellm's request/response Interactions
# API) are both under the single "gemini" provider dropdown entry, and
# dispatched on per model_id below — they share Google's account/API key but
# are otherwise unrelated APIs with different parameters and response shapes.
VEO_STATIC_MODELS = [
    "veo-3.1-fast-generate-preview",
    "veo-3.1-generate-preview",
    "veo-3.1-generate-001",
    "veo-3.1-lite-generate-preview",
    "veo-2.0-generate-001",
]

# The REST method Veo generation calls (litellm's avideo_generation ->
# POST {model}:predictLongRunning). Google's model list reports, per model,
# which methods it actually supports right now — model names alone aren't
# reliable, since Google retires/moves specific ids off this method without
# renaming them (e.g. veo-3.1-fast-generate-001 404s here as of 2026-09 while
# still resolving as a real model name).
VEO_GENERATION_ACTION = "predictLongRunning"

OMNI_STATIC_MODELS = [
    "gemini-omni-1.1-flash",
    "gemini-omni-flash-preview",
]

VEO_RESOLUTION_MAP = {Resolutions._1K: "720p", Resolutions._2K: "1080p"}
OMNI_RESOLUTION_LABELS = {
    Resolutions._360: "360p",
    Resolutions._720: "720p",
    Resolutions._1080: "1080p",
    Resolutions._4K: "4k",
}

VEO_VIDEO_SETTINGS = VideoSettings(
    SIZE=[Sizes._16_9, Sizes._9_16],
    RESOLUTIONS=[Resolutions._1K, Resolutions._2K],
    MIN_SECONDS=4,
    MAX_SECONDS=8,
)
OMNI_VIDEO_SETTINGS = VideoSettings(
    SIZE=[Sizes._16_9, Sizes._9_16],
    RESOLUTIONS=[Resolutions._360, Resolutions._720, Resolutions._1080, Resolutions._4K],
    MIN_SECONDS=3,
    MAX_SECONDS=10,
)


def _is_omni(model_id: str) -> bool:
    return "omni" in model_id.lower()


class GeminiModel(Model):
    """Google Gemini video generation via litellm's 'gemini/<model_id>' provider:
    Veo (text/image-to-video) and Omni Flash (text-to-video only, so far)."""

    PROVIDER = "gemini"

    _models_cache = None

    @classmethod
    def uses_interactions_api(cls, model_id: str | None = None) -> bool:
        return _is_omni(model_id or "")

    @classmethod
    def list_models(cls) -> list[str]:
        if cls._models_cache is not None:
            return cls._models_cache

        try:
            from google import genai

            models = []
            for model in genai.Client().models.list():
                name = getattr(model, "name", "") or ""
                if name.startswith("models/"):
                    name = name[len("models/"):]
                if "veo" in name.lower():
                    # Only offer it if Google's own listing says it still
                    # supports video generation. A model can resolve as a
                    # real name yet 404 on the actual generate call once
                    # Google retires it from this method (unknown/missing
                    # supported_actions is treated as "don't know" rather
                    # than excluded, so a leaner API response can't hide
                    # every model).
                    actions = getattr(model, "supported_actions", None)
                    if actions and VEO_GENERATION_ACTION not in actions:
                        continue
                    models.append(name)
                elif "omni" in name.lower():
                    models.append(name)
            cls._models_cache = models or (list(VEO_STATIC_MODELS) + list(OMNI_STATIC_MODELS))
        except Exception:
            cls._models_cache = list(VEO_STATIC_MODELS) + list(OMNI_STATIC_MODELS)

        return cls._models_cache

    @classmethod
    def image_to_video_model_ids(cls) -> list[str]:
        # Image-to-video is Veo-only for now; Omni Flash's image/video
        # conditioning isn't implemented yet (see README roadmap).
        return [model_id for model_id in cls.list_models() if not _is_omni(model_id)]

    @staticmethod
    def _negative_prompt_input():
        return io.String.Input(
            "negative_prompt",
            default="",
            multiline=True,
            optional=True,
            tooltip="Things to avoid in the generated video.",
        )

    @classmethod
    def video_settings_inputs(cls, model_id: str | None = None):
        if _is_omni(model_id or ""):
            return [
                OMNI_VIDEO_SETTINGS.size_input(),
                OMNI_VIDEO_SETTINGS.resolution_input(),
                OMNI_VIDEO_SETTINGS.seconds_input(),
            ]
        return [
            VEO_VIDEO_SETTINGS.size_input(),
            VEO_VIDEO_SETTINGS.resolution_input(),
            VEO_VIDEO_SETTINGS.seconds_input(),
            io.Combo.Input(
                "person_generation",
                options=["allow_all", "allow_adult"],
                default="allow_all",
                tooltip="Whether people may be generated in the video.",
            ),
            cls._negative_prompt_input(),
        ]

    @classmethod
    def image_to_video_settings_inputs(cls, model_id: str | None = None):
        return [
            VEO_VIDEO_SETTINGS.size_input(),
            VEO_VIDEO_SETTINGS.resolution_input(),
            VEO_VIDEO_SETTINGS.seconds_input(),
            reference_image_input(),
            io.Combo.Input(
                "person_generation",
                options=["allow_adult"],
                default="allow_adult",
                tooltip="Whether people may be generated in the video. Image-to-video only permits allow_adult.",
            ),
            cls._negative_prompt_input(),
        ]

    @classmethod
    def video_kwargs(cls, model_id: str, settings: dict) -> dict:
        if _is_omni(model_id):
            return {
                "response_format": {
                    "type": "video",
                    "aspect_ratio": settings["size"],
                    "resolution": OMNI_RESOLUTION_LABELS[settings["resolution"]],
                }
            }
        kwargs = {
            "aspectRatio": settings["size"],
            "resolution": VEO_RESOLUTION_MAP[settings["resolution"]],
            "durationSeconds": settings["seconds"],
            "personGeneration": settings["person_generation"],
        }
        if settings.get("negative_prompt"):
            kwargs["negativePrompt"] = settings["negative_prompt"]
        return kwargs

    @classmethod
    def image_to_video_kwargs(cls, model_id: str, settings: dict) -> dict:
        reference_image = settings.get("reference_image")
        if reference_image is None:
            raise ValueError("Image-to-video requires a reference_image input.")
        kwargs = cls.video_kwargs(model_id, settings)
        kwargs["input_reference"] = cls.image_tensor_to_bytesio(reference_image)
        return kwargs

    @classmethod
    def extract_video_bytes(cls, response) -> bytes:
        for step in getattr(response, "steps", None) or []:
            if step.get("type") != "model_output":
                continue
            for item in step.get("content") or []:
                if item.get("type") != "video":
                    continue
                data = item.get("data")
                if data:
                    return base64.b64decode(data)
                raise RuntimeError(
                    "Gemini Omni returned the video by reference (uri) instead of inline "
                    "base64 data; downloading a uri-delivered video isn't supported yet."
                )
        raise RuntimeError("Gemini Omni response contained no video output.")

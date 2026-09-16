from comfy_api.latest import io


class Model:
    """Base class for all provider/model integrations.

    Subclasses set PROVIDER and VIDEO_SETTINGS (a settings.video.VideoSettings
    instance declaring which SIZE/RESOLUTIONS subset and duration range this
    provider supports), and implement list_models() + video_kwargs().
    """

    PROVIDER: str = None
    VIDEO_SETTINGS = None

    @classmethod
    def uses_interactions_api(cls, model_id: str | None = None) -> bool:
        """True if this model must be called through litellm's request/response
        Interactions API (litellm.interactions.acreate) instead of the polling
        avideo_generation/avideo_status/avideo_content trio. A provider class
        can cover models that need either (e.g. Gemini's Veo vs. Omni Flash),
        so this is decided per model_id rather than being a fixed class flag."""
        return False

    @classmethod
    def list_models(cls) -> list[str]:
        """Return this provider's available model ids for text-to-video."""
        raise NotImplementedError(f"list_models not implemented for {cls.__name__}.")

    @classmethod
    def image_to_video_model_ids(cls) -> list[str]:
        """Model ids from list_models() that also support image-to-video.
        Defaults to all of them; override when only some do (e.g. Gemini's
        Veo models support it, but its Omni Flash models don't yet)."""
        return cls.list_models()

    @classmethod
    def video_settings_inputs(cls, model_id: str | None = None):
        """Build the io.Input list revealed once a specific model is selected."""
        if cls.VIDEO_SETTINGS is None:
            raise NotImplementedError(f"{cls.__name__} does not support video generation.")
        return [
            cls.VIDEO_SETTINGS.size_input(),
            cls.VIDEO_SETTINGS.resolution_input(),
            cls.VIDEO_SETTINGS.seconds_input(),
        ]

    @classmethod
    def video_kwargs(cls, model_id: str, settings: dict) -> dict:
        """Translate the generic {size, resolution, seconds, ...} dict captured by
        the node's DynamicCombo into the litellm avideo_generation kwargs this
        provider's API expects (e.g. Gemini's aspectRatio/resolution/durationSeconds)."""
        raise NotImplementedError(f"video_kwargs not implemented for {cls.__name__}.")

    @classmethod
    def image_to_video_settings_inputs(cls, model_id: str | None = None):
        """Build the io.Input list revealed once a specific model is selected,
        for the image-to-video ('image' source) path. Distinct from
        video_settings_inputs() because providers can genuinely differ here
        (e.g. Gemini restricts person_generation to fewer options)."""
        raise NotImplementedError(f"{cls.__name__} does not support image-to-video.")

    @classmethod
    def image_to_video_kwargs(cls, model_id: str, settings: dict) -> dict:
        """Translate the generic settings dict (including the reference image
        tensor) into the litellm avideo_generation kwargs this provider's API
        expects for image-to-video."""
        raise NotImplementedError(f"image_to_video_kwargs not implemented for {cls.__name__}.")

    @classmethod
    def extract_video_bytes(cls, response) -> bytes:
        """USES_INTERACTIONS_API providers only: pull the generated video's raw
        bytes out of the litellm InteractionsAPIResponse returned by
        litellm.interactions.acreate()."""
        raise NotImplementedError(f"extract_video_bytes not implemented for {cls.__name__}.")

    @staticmethod
    def image_tensor_to_bytesio(image_tensor):
        """Convert a ComfyUI IMAGE tensor ([B, H, W, C] float32 in [0, 1]) into
        a single PNG-encoded BytesIO from its first frame, for providers whose
        API takes exactly one reference image (e.g. litellm's avideo_generation
        input_reference — Veo only). If the tensor is a batch of more than one
        image, the rest are silently dropped; callers that accept multiple
        images should use image_tensor_to_bytesio_list instead."""
        return Model.image_tensor_to_bytesio_list(image_tensor)[0]

    @staticmethod
    def image_tensor_to_bytesio_list(image_tensor):
        """Convert a ComfyUI IMAGE tensor ([B, H, W, C] float32 in [0, 1]) into
        one PNG-encoded BytesIO per frame in its batch, for providers that
        accept multiple reference images. A user builds that batch upstream
        with ComfyUI's own batching nodes (e.g. Batch Images) — this node has
        no separate multi-image socket.
        Imports are deferred: torch/numpy/PIL are only available inside a real
        ComfyUI install, not in this package's own test environment."""
        from io import BytesIO

        import numpy as np
        from PIL import Image

        frames = image_tensor if image_tensor.ndim == 4 else image_tensor.unsqueeze(0)
        buffers = []
        for frame in frames:
            array = (frame.cpu().numpy() * 255).astype(np.uint8)
            buffer = BytesIO()
            Image.fromarray(array).save(buffer, format="PNG")
            buffer.seek(0)
            buffers.append(buffer)
        return buffers

    @classmethod
    def model_combo_option(cls, mode="text"):
        """Build this provider's DynamicCombo.Option: a nested 'model' combo where
        each model reveals this provider's settings for the given source mode
        ("text" = text-to-video, "image" = image-to-video)."""
        if mode == "text":
            model_ids = cls.list_models()
            build_inputs = cls.video_settings_inputs
        else:
            model_ids = cls.image_to_video_model_ids()
            build_inputs = cls.image_to_video_settings_inputs
        return io.DynamicCombo.Option(
            cls.PROVIDER,
            [
                io.DynamicCombo.Input(
                    "model",
                    options=[
                        io.DynamicCombo.Option(model_id, build_inputs(model_id))
                        for model_id in model_ids
                    ],
                ),
            ],
        )

    # --- Image generation (litellm aimage_generation/aimage_edit) ---
    # Mirrors the video methods above: list_image_models()/image_settings_inputs()/
    # image_kwargs() for text-to-image, image_to_image_model_ids()/
    # image_to_image_settings_inputs()/image_to_image_kwargs() for image-to-image.

    @classmethod
    def list_image_models(cls) -> list[str]:
        """Return this provider's available model ids for text-to-image."""
        raise NotImplementedError(f"list_image_models not implemented for {cls.__name__}.")

    @classmethod
    def image_to_image_model_ids(cls) -> list[str]:
        """Model ids from list_image_models() that also support image-to-image
        (a reference image + prompt in, an edited/composed image out). Defaults
        to all of them; override when only some do."""
        return cls.list_image_models()

    @classmethod
    def image_settings_inputs(cls, model_id: str | None = None):
        """Build the io.Input list revealed once a specific image model is selected."""
        raise NotImplementedError(f"{cls.__name__} does not support image generation.")

    @classmethod
    def image_kwargs(cls, model_id: str, settings: dict) -> dict:
        """Translate the generic settings dict into the litellm aimage_generation
        kwargs this provider's API expects."""
        raise NotImplementedError(f"image_kwargs not implemented for {cls.__name__}.")

    @classmethod
    def image_to_image_settings_inputs(cls, model_id: str | None = None):
        """Build the io.Input list revealed once a specific model is selected,
        for the image-to-image ('image' source) path."""
        raise NotImplementedError(f"{cls.__name__} does not support image-to-image.")

    @classmethod
    def image_to_image_kwargs(cls, model_id: str, settings: dict) -> dict:
        """Translate the generic settings dict (including the reference image
        tensor) into the litellm aimage_edit kwargs this provider's API expects."""
        raise NotImplementedError(f"image_to_image_kwargs not implemented for {cls.__name__}.")

    @classmethod
    def image_model_combo_option(cls, mode="text"):
        """Same as model_combo_option(), for the image-generation node's
        provider/model DynamicCombo ("text" = text-to-image, "image" = image-to-image)."""
        if mode == "text":
            model_ids = cls.list_image_models()
            build_inputs = cls.image_settings_inputs
        else:
            model_ids = cls.image_to_image_model_ids()
            build_inputs = cls.image_to_image_settings_inputs
        return io.DynamicCombo.Option(
            cls.PROVIDER,
            [
                io.DynamicCombo.Input(
                    "model",
                    options=[
                        io.DynamicCombo.Option(model_id, build_inputs(model_id))
                        for model_id in model_ids
                    ],
                ),
            ],
        )

    @staticmethod
    def image_bytes_list_from_response(image_response) -> list[bytes]:
        """Extract raw image bytes from a litellm ImageResponse: base64-decode
        each item's b64_json, or fetch its url if that's all the provider gave
        (e.g. RunwayML's image endpoint only returns a hosted url, never b64)."""
        import base64

        import httpx

        results = []
        for item in getattr(image_response, "data", None) or []:
            b64_json = getattr(item, "b64_json", None)
            if b64_json:
                results.append(base64.b64decode(b64_json))
                continue
            url = getattr(item, "url", None)
            if url:
                response = httpx.get(url)
                response.raise_for_status()
                results.append(response.content)
                continue
            raise RuntimeError("Image response contained neither b64_json nor url data.")
        return results

    @staticmethod
    def image_bytes_list_to_tensor(image_bytes_list):
        """Decode a list of image byte strings (PNG/JPEG/etc) into one batched
        ComfyUI IMAGE tensor ([B, H, W, C] float32 in [0, 1]).
        Imports are deferred: torch/numpy/PIL are only available inside a real
        ComfyUI install, not in this package's own test environment."""
        from io import BytesIO

        import numpy as np
        import torch
        from PIL import Image

        arrays = []
        for image_bytes in image_bytes_list:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            arrays.append(np.array(image).astype(np.float32) / 255.0)
        return torch.from_numpy(np.stack(arrays, axis=0))

import torch

from PIL import Image
from sentence_transformers import SentenceTransformer


class ImageEmbedder:

    def __init__(self, multilingual=True):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.image_model_name = "clip-ViT-B-32"

        self.image_model = SentenceTransformer(
            self.image_model_name,
            device=self.device
        )

        self.multilingual = multilingual

        if multilingual:

            self.text_model_name = (
                "sentence-transformers/"
                "clip-ViT-B-32-multilingual-v1"
            )

            self.text_model = SentenceTransformer(
                self.text_model_name,
                device=self.device
            )

        else:

            self.text_model_name = self.image_model_name
            self.text_model = self.image_model

        self.dimension = (
            self.image_model.get_embedding_dimension()
        )

        print("Modele image :", self.image_model_name)
        print("Modele texte :", self.text_model_name)
        print("Device :", self.device)
        print("Dimension :", self.dimension)

    def encode_images(self, images):

        images = [
            image.convert("RGB")
            for image in images
        ]

        return self.image_model.encode(
            images,
            batch_size=8,
            normalize_embeddings=True,
            show_progress_bar=False
        )

    def encode_image(self, image):

        return self.encode_images([image])[0]

    def encode_text(self, query):

        return self.text_model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

    def encode_file(self, image_path):

        with Image.open(image_path) as image:

            return self.encode_image(image)


import os
import io
from pathlib import Path

from minio import Minio
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")


class MinioStore:

    def __init__(self):

        self.client = Minio(
            "localhost:9000",
            access_key=os.environ["MINIO_ROOT_USER"],
            secret_key=os.environ["MINIO_ROOT_PASSWORD"],
            secure=False
        )

        self.bucket = "maintidoc"

    def initialize(self):

        if not self.client.bucket_exists(self.bucket):

            self.client.make_bucket(self.bucket)

        print("Bucket :", self.bucket)

    def upload_file(self, file_path, object_key,
                    content_type="application/octet-stream"):

        self.client.fput_object(
            bucket_name=self.bucket,
            object_name=object_key,
            file_path=str(file_path),
            content_type=content_type
        )

        return object_key

    def upload_bytes(self, data, object_key,
                     content_type="application/octet-stream"):

        self.client.put_object(
            bucket_name=self.bucket,
            object_name=object_key,
            data=io.BytesIO(data),
            length=len(data),
            content_type=content_type
        )

        return object_key

    def download_bytes(self, object_key):

        response = self.client.get_object(
            self.bucket,
            object_key
        )

        try:
            return response.read()

        finally:
            response.close()
            response.release_conn()

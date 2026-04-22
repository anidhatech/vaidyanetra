"""
MinIO / S3-compatible object-storage wrapper for VaidyaNetra.

Provides a thin, typed interface over the ``minio`` SDK for uploading,
downloading, and generating presigned URLs.
"""

from __future__ import annotations

import io
from datetime import timedelta
from typing import BinaryIO, Optional

from minio import Minio
from minio.error import S3Error

from vaidyanetra.common.config import Settings, get_settings
from vaidyanetra.common.utils.logging import get_logger

logger = get_logger(__name__)

# Module-level singleton
_client: MinIOStorage | None = None


class StorageError(Exception):
    """Raised when a storage operation fails."""


class MinIOStorage:
    """
    High-level wrapper around the MinIO Python SDK.

    Args:
        settings: Application settings.  Uses ``get_settings()`` when
            omitted.

    Example::

        storage = MinIOStorage()
        storage.upload_bytes(b"hello", "docs/test.txt", "text/plain")
        url = storage.presigned_url("docs/test.txt")
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = Minio(
            endpoint=self._settings.MINIO_URL,
            access_key=self._settings.MINIO_ACCESS_KEY,
            secret_key=self._settings.MINIO_SECRET_KEY,
            secure=self._settings.MINIO_SECURE,
        )
        self._bucket = self._settings.MINIO_BUCKET_NAME

    # ── Bucket management ────────────────────────────────────────────

    def ensure_bucket(self) -> None:
        """
        Create the default bucket if it does not already exist.

        Raises:
            StorageError: If the bucket creation fails.
        """
        try:
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
                logger.info("minio_bucket_created", bucket=self._bucket)
        except S3Error as exc:
            raise StorageError(f"Failed to ensure bucket: {exc}") from exc

    # ── Upload ───────────────────────────────────────────────────────

    def upload_file(
        self,
        file_path: str,
        object_name: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        """
        Upload a local file to object storage.

        Args:
            file_path: Path to the local file.
            object_name: Destination key in the bucket.
            content_type: MIME type of the object.

        Returns:
            The object name (storage key).

        Raises:
            StorageError: On upload failure.
        """
        try:
            self._client.fput_object(
                self._bucket,
                object_name,
                file_path,
                content_type=content_type,
            )
            logger.info(
                "minio_file_uploaded",
                object_name=object_name,
                content_type=content_type,
            )
            return object_name
        except S3Error as exc:
            raise StorageError(
                f"Failed to upload '{object_name}': {exc}"
            ) from exc

    def upload_bytes(
        self,
        data: bytes,
        object_name: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        """
        Upload raw bytes to object storage.

        Args:
            data: Raw byte content.
            object_name: Destination key.
            content_type: MIME type.

        Returns:
            The object name.

        Raises:
            StorageError: On upload failure.
        """
        try:
            stream = io.BytesIO(data)
            self._client.put_object(
                self._bucket,
                object_name,
                stream,
                length=len(data),
                content_type=content_type,
            )
            logger.info(
                "minio_bytes_uploaded",
                object_name=object_name,
                size=len(data),
            )
            return object_name
        except S3Error as exc:
            raise StorageError(
                f"Failed to upload bytes to '{object_name}': {exc}"
            ) from exc

    def upload_stream(
        self,
        stream: BinaryIO,
        object_name: str,
        length: int,
        content_type: str = "application/octet-stream",
    ) -> str:
        """
        Upload a file-like stream to object storage.

        Args:
            stream: Readable binary stream.
            object_name: Destination key.
            length: Exact byte length of the stream.
            content_type: MIME type.

        Returns:
            The object name.

        Raises:
            StorageError: On upload failure.
        """
        try:
            self._client.put_object(
                self._bucket,
                object_name,
                stream,
                length=length,
                content_type=content_type,
            )
            logger.info(
                "minio_stream_uploaded",
                object_name=object_name,
                size=length,
            )
            return object_name
        except S3Error as exc:
            raise StorageError(
                f"Failed to upload stream to '{object_name}': {exc}"
            ) from exc

    # ── Download ─────────────────────────────────────────────────────

    def download_bytes(self, object_name: str) -> bytes:
        """
        Download an object as raw bytes.

        Args:
            object_name: Key of the object to download.

        Returns:
            The object content as ``bytes``.

        Raises:
            StorageError: If the download fails.
        """
        try:
            response = self._client.get_object(self._bucket, object_name)
            data = response.read()
            response.close()
            response.release_conn()
            return data
        except S3Error as exc:
            raise StorageError(
                f"Failed to download '{object_name}': {exc}"
            ) from exc

    def download_file(self, object_name: str, file_path: str) -> str:
        """
        Download an object to a local file.

        Args:
            object_name: Key of the object to download.
            file_path: Destination path on the local filesystem.

        Returns:
            The local file path.

        Raises:
            StorageError: If the download fails.
        """
        try:
            self._client.fget_object(self._bucket, object_name, file_path)
            return file_path
        except S3Error as exc:
            raise StorageError(
                f"Failed to download '{object_name}' to '{file_path}': {exc}"
            ) from exc

    # ── Presigned URLs ───────────────────────────────────────────────

    def presigned_url(
        self,
        object_name: str,
        expires: timedelta | None = None,
    ) -> str:
        """
        Generate a presigned GET URL for an object.

        Args:
            object_name: Key of the object.
            expires: URL lifetime. Defaults to 1 hour.

        Returns:
            A presigned URL string.

        Raises:
            StorageError: If URL generation fails.
        """
        if expires is None:
            expires = timedelta(hours=1)
        try:
            return self._client.presigned_get_object(
                self._bucket, object_name, expires=expires
            )
        except S3Error as exc:
            raise StorageError(
                f"Failed to create presigned URL for '{object_name}': {exc}"
            ) from exc

    def presigned_put_url(
        self,
        object_name: str,
        expires: timedelta | None = None,
    ) -> str:
        """
        Generate a presigned PUT URL for direct client uploads.

        Args:
            object_name: Destination key.
            expires: URL lifetime. Defaults to 1 hour.

        Returns:
            A presigned URL string.

        Raises:
            StorageError: If URL generation fails.
        """
        if expires is None:
            expires = timedelta(hours=1)
        try:
            return self._client.presigned_put_object(
                self._bucket, object_name, expires=expires
            )
        except S3Error as exc:
            raise StorageError(
                f"Failed to create presigned PUT URL for '{object_name}': {exc}"
            ) from exc

    # ── Delete ───────────────────────────────────────────────────────

    def delete(self, object_name: str) -> None:
        """
        Delete an object from storage.

        Args:
            object_name: Key of the object to remove.

        Raises:
            StorageError: If deletion fails.
        """
        try:
            self._client.remove_object(self._bucket, object_name)
            logger.info("minio_object_deleted", object_name=object_name)
        except S3Error as exc:
            raise StorageError(
                f"Failed to delete '{object_name}': {exc}"
            ) from exc

    # ── Existence check ──────────────────────────────────────────────

    def exists(self, object_name: str) -> bool:
        """
        Check whether an object exists in the bucket.

        Args:
            object_name: Key to check.

        Returns:
            ``True`` if the object exists, ``False`` otherwise.
        """
        try:
            self._client.stat_object(self._bucket, object_name)
            return True
        except S3Error:
            return False


def get_storage() -> MinIOStorage:
    """
    Return (and cache) a module-level :class:`MinIOStorage` instance.

    Returns:
        A configured :class:`MinIOStorage` singleton.
    """
    global _client
    if _client is None:
        _client = MinIOStorage()
        _client.ensure_bucket()
    return _client

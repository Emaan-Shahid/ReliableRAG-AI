from pydantic import BaseModel
from typing import Optional


class DocumentMetadata(BaseModel):
    technology: str
    version: str
    document_type: str = "documentation"
    source: str
    file_path: Optional[str] = None
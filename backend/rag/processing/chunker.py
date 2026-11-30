from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:


    def __init__(
        self,
        chunk_size=1200,
        chunk_overlap=150
    ):

        self.splitter = RecursiveCharacterTextSplitter(

            chunk_size=chunk_size,

            chunk_overlap=chunk_overlap,

            separators=[
                "\n\n",
                "\n",
                " ",
                ""
            ]

        )



    def chunk_documents(self, documents):

        chunks = []


        for document in documents:


            text = document["text"]

            metadata = document["metadata"].model_dump()



            text_chunks = self.splitter.split_text(
                text
            )



            for chunk in text_chunks:


                # remove tiny chunks
                if len(chunk.strip()) < 100:
                    continue



                chunks.append(

                    {
                        "text": chunk,

                        "metadata": metadata

                    }

                )


        return chunks
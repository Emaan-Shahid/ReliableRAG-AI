from pathlib import Path
from bs4 import BeautifulSoup
import markdown

from rag.processing.metadata import DocumentMetadata


class DocumentLoader:

    def __init__(self, dataset_path):

        self.dataset_path = Path(dataset_path)

        # folders that contain useless website files
        self.ignore_folders = [
            "overrides",
            "img",
            "images",
            "styles",
            "scripts",
            ".github",
            "assets",
            "blog",

            # non-English documentation
            "de",
            "es",
            "fr",
            "ja",
            "ko",
            "ru",
            "tr",
            "zh"
        ]


        # useless files
        self.ignore_files = [
            "missing-translation.md",
            "contributing.md"
        ]



    def should_ignore(self, file_path):

        # ignore folders
        if any(
            folder in file_path.parts
            for folder in self.ignore_folders
        ):
            return True


        # ignore files
        if file_path.name.lower() in self.ignore_files:
            return True


        return False



    def clean_text(self, text):

        cleaned_lines = []


        for line in text.splitlines():

            line = line.strip()


            if line:

                cleaned_lines.append(line)


        return "\n".join(cleaned_lines)



    def clean_html(self, html):

        soup = BeautifulSoup(
            html,
            "lxml"
        )


        # remove webpage components
        for tag in soup(
            [
                "script",
                "style",
                "nav",
                "footer",
                "header"
            ]
        ):

            tag.decompose()



        text = soup.get_text(
            separator="\n"
        )


        return self.clean_text(text)



    def load_file(self, file_path):

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as file:

                content = file.read()



            extension = file_path.suffix.lower()



            # HTML documentation
            if extension == ".html":

                return self.clean_html(content)



            # Markdown documentation
            elif extension == ".md":

                html = markdown.markdown(
                    content
                )

                return self.clean_html(html)



        except Exception as e:

            print(
                f"Error loading {file_path}: {e}"
            )



        return None




    def extract_metadata(
        self,
        technology,
        version,
        file_path
    ):


        technology = technology.replace(
            "_",
            " "
        ).title()



        # remove repository naming style
        version = version.replace(
            "fastapi-",
            ""
        )



        return DocumentMetadata(

            technology=technology,

            version=version,

            document_type="documentation",

            source=str(file_path)

        )




    def load_documents(self):

        documents = []

        document_id = 0



        for technology in self.dataset_path.iterdir():


            if not technology.is_dir():

                continue



            for version in technology.iterdir():


                if not version.is_dir():

                    continue




                for file in version.rglob("*"):



                    if not file.is_file():

                        continue



                    if self.should_ignore(file):

                        continue



                    if file.suffix.lower() not in [
                        ".html",
                        ".md"
                    ]:

                        continue




                    text = self.load_file(file)



                    if not text:

                        continue



                    # remove tiny useless files
                    if len(text) < 200:

                        continue




                    metadata = self.extract_metadata(

                        technology.name,

                        version.name,

                        file

                    )



                    documents.append(

                        {
                            "id": document_id,

                            "text": text,

                            "metadata": metadata

                        }

                    )



                    document_id += 1



        return documents
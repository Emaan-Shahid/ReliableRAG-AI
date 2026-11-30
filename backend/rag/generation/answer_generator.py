import os
from dotenv import load_dotenv
import google.generativeai as genai


load_dotenv()


class AnswerGenerator:

    def __init__(
        self,
        model_name="gemini-3.8-flash"
):

        api_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY missing"
            )


        genai.configure(
            api_key=api_key
        )


        self.model = genai.GenerativeModel(
            model_name
)



    def generate(
        self,
        question,
        context,
        warning=None
    ):


        prompt = f"""

You are ReliableRAG, a software documentation assistant.

Answer the question using ONLY the provided documentation.

Rules:
- Never hallucinate.
- Mention documentation version.
- Mention source file.
- If the answer is unavailable, say so.


Question:

{question}


Documentation Context:

{context}


"""


        if warning:

            prompt += f"""

Version warning:

{warning}

"""


        response = self.model.generate_content(
            prompt
        )


        return response.text
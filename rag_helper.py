from openai import OpenAI

INSTRUCTIONS = '''
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
'''

PROMPT_TEMPLATE = '''
QUESTION: {question}

CONTEXT:
{context}
'''.strip()


class RAGBase:

    def __init__(
        self,
        index,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model='qwen3:8b',
        show_context=False
    ):
        self.index = index
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model
        self.show_context = show_context

    def search(self, query, filter_dict=None, boost_dict=None, num_results=5):
        # boost_dict = {'question': 3.0, 'section': 0.5}
        # filter_dict = {'course': self.course}
        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def build_context(self, search_results):
        lines = []

        for doc in search_results:
            lines.append(doc['content'])
            # lines.append(doc['section'])
            # lines.append('Q: ' + doc['question'])
            # lines.append('A: ' + doc['answer'])
            # lines.append('')

        return '\n'.join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        if self.show_context:
            print(context)
        return self.prompt_template.format(
            question=query, context=context
        )

    def llm_answer(self, messages: list) -> str:
        """
        A single function to call either local Ollama models or official OpenAI models.
        
        Sample messages:
            messages=[{"role": "user", "content": "Why is the sky blue?"}]
        """
        
        # 1. Check if the requested model is a known local Ollama model.
        # Add any other local models you have pulled to this list.
        local_models = ['qwen3:8b']
        
        if self.model in local_models:
            # Point to your local Ollama instance
            client = OpenAI(
                base_url='http://localhost:11434/v1',
                api_key='ollama'  # Ollama requires a placeholder string here but ignores it
            )
        else:
            # Point to the official OpenAI cloud servers
            # This will automatically use your OS environment variable: os.environ["OPENAI_API_KEY"]
            # client = OpenAI()
            print("Please specify a local model.")

        # 2. Fire the request using the industry-standard format
        response = client.chat.completions.create(
            model=self.model,
            messages=messages
        )
        
        return response
    
    def llm(self, prompt):
        input_messages = [
            {'role': 'developer', 'content': self.instructions},
            {'role': 'user', 'content': prompt}
        ]

        response = self.llm_answer(
            messages=input_messages
        )

        return response

    def rag(self, query, filter_dict):
        search_results = self.search(query, filter_dict)
        prompt = self.build_prompt(query, search_results)
        answer = self.llm(prompt)
        return answer.choices[0].message.content
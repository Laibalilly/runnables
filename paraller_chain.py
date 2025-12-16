from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model1= ChatOpenAI(model="gpt-4o-mini")
model2= ChatOpenAI(model="gpt-3.5-turbo")
prompt1=PromptTemplate(
    template="create notes on the following:{topic}",
    input_variables=["topic"]
)
prompt2=PromptTemplate(
    template="generate FAQs for the given notes:{notes}",
    input_variables=["notes"]
)
prompt3=PromptTemplate(
    template="merge the notes and faqs into a comprehensive article:{notes}\n{faqs}",
input_variables=["notes","faqs"]
)
output=StrOutputParser()
parallel_chain = RunnableParallel({
    'notes': model1 | prompt1,
    'faqs': model2 | prompt2
})
chain = parallel_chain | prompt3 | output
result=chain.invoke({'topic':'love'})
print (result)
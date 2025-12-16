from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableSequence,RunnablePassthrough,RunnableBranch
from pydantic import BaseModel,Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

model= ChatOpenAI()

class story(BaseModel):
    genre:str=Field(description='genre of the story'),
    mood:Literal['happy','sad','exciting']=Field(description='mood of the story'),

story_prompt1= PromptTemplate(
    template="write a {mood}{genre} of the story",
    input_variables=['mood','genre']
)
title_prompt2= PromptTemplate(
    template="give a title to the story:{story}",
    input_variables=['story']
)
output= StrOutputParser()
passthroughchain=RunnablePassthrough()
parallel_chain = RunnableSequence(
   story_prompt1 | model | output,
    title_prompt2 | model | output
)
branch_chain=RunnableBranch((
    lambda x:x['mood']=='happy',
    parallel_chain
    ),
    passthroughchain    
)

final_chain= branch_chain|output
result= final_chain.invoke({'mood':'happy','genre':'comedy'})
print(result)
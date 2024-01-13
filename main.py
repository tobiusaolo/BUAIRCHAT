from fastapi import FastAPI,UploadFile, File,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import openai
from utils.utils import  load_api_key,process_files_and_create_json,query
import os
import asyncio
from tempfile import NamedTemporaryFile


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



class PromptRequest(BaseModel):
    prompt: str

@app.post("/ask")
async  def ask(prompt_data:PromptRequest):
    try:   
        api_key = load_api_key()
        openai.api_key = api_key    
        res =process_files_and_create_json(prompt_data.prompt)
        return res
    except Exception as e:
        return [{"error":f"An error occurred:{str(e)}"}]
    
@app.post("/voicequestion")
async def voice_question(voice_note: UploadFile = File(...)):
    try:
        with NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp.write(await voice_note.read())
            tmp_filename = tmp.name

        max_retries = 5
        wait_time = 5  # seconds
        for attempt in range(max_retries):
            response = query(tmp_filename)
            if "estimated_time" in response:
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    raise HTTPException(status_code=503, detail="Model loading timeout")
            api_key = load_api_key()
            openai.api_key = api_key  
            res =process_files_and_create_json(response["text"])
            return res
        os.remove(tmp_filename)  # Clean up the temporary file
    except Exception as e:
        os.remove(tmp_filename)  # Ensure cleanup even if an error occurs
        return {"error": f"An error occurred: {str(e)}"}

    return {"error": "Model failed to load within the expected time"}



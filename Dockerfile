FROM python:3.10 

WORKDIR /app

RUN apt-get update

ADD requirements.txt .


RUN pip install -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--reload", "--host", "0.0.0.0", "--port", "8080"] 
# nlp/urls.py
from django.urls import path
from django.http import HttpResponse

# Vue test pour éviter les erreurs
def home(request):
    return HttpResponse("NLP Home Page")

urlpatterns = [
    path('', home, name='nlp_home'),
]

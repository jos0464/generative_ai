# dl/urls.py
from django.urls import path
from django.http import HttpResponse

# Petite vue de test pour éviter les erreurs
def home(request):
    return HttpResponse("DL Home Page")

urlpatterns = [
    path('', home, name='dl_home'),
]

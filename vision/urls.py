# vision/urls.py
from django.urls import path
from django.http import HttpResponse

# Vue test pour éviter les erreurs
def home(request):
    return HttpResponse("Vision Home Page")

urlpatterns = [
    path('', home, name='vision_home'),
]

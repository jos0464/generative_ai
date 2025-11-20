from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

# 1️⃣ Définir urlpatterns principal
urlpatterns = [
    path('admin/', admin.site.urls),
    path('ml/', include('ml.urls')),        # Machine Learning (datasets + ML classique)
    path('dl/', include('dl.urls')),        # Deep Learning
    path('nlp/', include('nlp.urls')),      # NLP / Text processing
    path('llm/', include('llm.urls')),      # LLM / génération de texte
    path('vision/', include('vision.urls')), # Vision / images
    # utils n’a généralement pas de urls directes
]

# 2️⃣ Ajouter les fichiers media en DEBUG
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

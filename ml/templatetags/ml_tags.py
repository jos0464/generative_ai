import os
from django import template
from django.conf import settings

register = template.Library()

@register.filter
def file_exists(url):
    """
    Vérifie si un fichier référencé par FileField existe réellement dans MEDIA_ROOT.
    url = dataset.model_file.url
    """
    if not url:
        return False

    # Convertit /media/models/xxx.pkl en chemin absolu
    relative_path = url.replace(settings.MEDIA_URL, "")
    full_path = os.path.join(settings.MEDIA_ROOT, relative_path)

    return os.path.isfile(full_path)

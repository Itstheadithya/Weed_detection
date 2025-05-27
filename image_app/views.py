# image_app/views.py
import os
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from plant_detection import detect_plant  # Import your detection library

def image_upload(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']
        model_type = request.POST.get('model_type', 'resnet')  # Get model type from user input

        fs = FileSystemStorage()
        filename = fs.save(image_file.name, image_file)
        file_path = fs.path(filename)

        output_filename = 'detected_' + filename
        output_path = fs.path(output_filename)

        try:
            detected_image_path, detections = detect_plant(file_path, output_path, model_type)
            context = {
                'file_url': fs.url(filename),
                'output_file_url': fs.url(output_filename),
                'detections': detections,
                'selected_model': model_type,
            }
        except Exception as e:
            context['error'] = str(e)

    return render(request, 'image_analysis.html', context)

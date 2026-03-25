"""
Institution: Institute of Computing - University of Campinas (IC/Unicamp)
Project: White Mold 
Description: Convert supervisely annotations to other formats from original images of SWM dataset
Creates bounding box images from the predictions.
Author: Rubens de Castro Pereira
Advisors: 
    Prof. Dr. Hélio Pedrini - advisor at IC-Unicamp
    Prof. Dr. Díbio Leandro Borges - coadvisor at CIC-UnB
    Prof. Dr. Murillo Lobo Jr. - coadvisor at Embrapa Rice and Beans
    Prof. Dr. Ricardo da Silva Torres - supervisor at AIN of Wageningen University & Research
Date: 23/03/2026
Version: 1.0
Command line:
- python .\my-python-modules\manage_convert_annotations_swm_dataset.py --os windows --parameter convert_annotations_swm_dataset.json
"""

# Basic python and ML Libraries
import ast
import os
# from datetime import datetime
import argparse

import pandas as pd
import random 

# Importing python modules
from common.tasks import Tasks
# from common.manage_log import *
from common.utils import *
# from common.entity.COCODataset import *
from common.image_utils import ImageUtils
from common.entity.ImageAnnotation import ImageAnnotation


# ###########################################
# Constants
# ###########################################
LINE_FEED = '\n'
NEW_FILE = True

# possible basic colors for bounding box
BGRBOXCOLOR_RED     = [0, 0, 255]       # red
BGRBOXCOLOR_GREEN   = [0, 255, 0]     # green
BGRBOXCOLOR_BLUE    = [255, 0, 0]      # blue
BGRBOXCOLOR_YELLOW  = [0, 255, 255]  # yellow
BGRBOXCOLOR_CYAN    = [255, 255, 0]    # cyan
BGRBOXCOLOR_MAGENTA = [255, 0, 255] # magenta
BGRBOXCOLOR_WHITE   = [255, 255, 255] # white
BGRBOXCOLOR_BLACK   = [0, 0, 0]       # black
BGRBOXCOLOR_GRAY    = [128, 128, 128]  # gray
BGRBOXCOLOR_ORANGE  = [0, 165, 255]  # orange

APOTHECIUM_COLOR = BGRBOXCOLOR_BLUE
MATURE_SCLEROTIUM_COLOR = BGRBOXCOLOR_RED
WHITE_MOLD_COLOR = BGRBOXCOLOR_ORANGE


# ###########################################
# Application Methods
# ###########################################

# ###########################################
# Methods of Level 1
# ###########################################

def main():
    """
    Main method to convert annotations.
    """
 
    parser = argparse.ArgumentParser(description="Example script with arguments")
    parser.add_argument("--os", type=str, help="Operational System")
    parser.add_argument("--parameter", type=str, help="Parameter File")
    args = parser.parse_args()
    print("Operational system:", args.os)
    print("Parameter file:", args.parameter)
    if args.os not in ['windows', 'linux']:
        print(f'')
        print(f'Attention: missing parameters in the command line: "linux" or "windows"')
        print(f'')
        exit()
    if args.parameter is None:
        print(f'')
        print(f'Attention: missing parameters in the command line: "parameter filename"')
        print(f'')
        exit()
        
    # setting dictionary initial parameters for processing
    if args.os == "windows":
        full_path_project = 'E:\Doctorate\White-Mold-Applications\swm-dataset-processing'
    else:        
        full_path_project = '/home/lovelace/proj/proj939/rubenscp/research/white-mold-applications/swm-dataset-processing'
        
    # getting application parameters 
    parameters_filename = args.parameter
    parameters = get_parameters(full_path_project, parameters_filename)

    # arranging paths and folders according to OS running
    arrange_paths_and_folders_according_to_os_running(parameters, args.os)

    # printing parameters for checking
    print(json.dumps(parameters, indent=4))

    # processing the creation of bounding box images from predictions
    process_image_annotations(parameters)


# ###########################################
# Methods of Level 2
# ###########################################

def get_parameters(full_path_project, parameters_filename):
    '''
    Get dictionary parameters for processing
    '''    
    # getting parameters 
    path_and_parameters_filename = os.path.join(full_path_project, parameters_filename)
    parameters = Utils.read_json_parameters(path_and_parameters_filename)

    # returning parameters 
    return parameters


def arrange_paths_and_folders_according_to_os_running(parameters, arg_os):
    if arg_os == "windows":
        parameters['processing']['research_root_folder'] = parameters['processing']['research_root_folder_windows']
        parameters['input']['dataset_folder'] = os.path.join(
            parameters['input']['dataset_folder_windows']
        )
    else:
        parameters['processing']['research_root_folder'] = parameters['processing']['research_root_folder_cenapad']
        parameters['input']['dataset_folder'] = os.path.join(
            parameters['input']['dataset_folder_cenapad']
        )
    print(f'Operating System: {arg_os}')
    print(f"Research Root Folder: {parameters['processing']['research_root_folder']}")  
    print(f'')

    # setting output base folder
    output_base_folder = os.path.join(
        parameters['processing']['research_root_folder'],
        parameters['output']['output_base_folder'],
    )
    parameters['output']['output_base_folder'] = output_base_folder
    Utils.remove_directory(output_base_folder)
    Utils.create_directory(output_base_folder)

    # setting output folder for YOLO annotations 
    output_yolo_format_folder = os.path.join(
        output_base_folder,
        parameters['output']['output_yolo_format_folder'],
    )
    parameters['output']['output_yolo_format_folder'] = output_yolo_format_folder
    Utils.remove_directory(output_yolo_format_folder)
    Utils.create_directory(output_yolo_format_folder)
    
    output_yolo_format_train_images_folder = os.path.join(
        output_yolo_format_folder, 'train', 'images'
    )
    parameters['output']['output_yolo_format_train_images_folder'] = output_yolo_format_train_images_folder
    Utils.create_directory(output_yolo_format_train_images_folder)

    output_yolo_format_train_labels_folder = os.path.join(
        output_yolo_format_folder, 'train', 'labels'
    )
    parameters['output']['output_yolo_format_train_labels_folder'] = output_yolo_format_train_labels_folder
    Utils.create_directory(output_yolo_format_train_labels_folder)

    output_yolo_format_train_bbox_folder = os.path.join(
        output_yolo_format_folder, 'train', 'bbox'
    )
    parameters['output']['output_yolo_format_train_bbox_folder'] = output_yolo_format_train_bbox_folder
    Utils.create_directory(output_yolo_format_train_bbox_folder)

    output_yolo_format_valid_images_folder = os.path.join(
        output_yolo_format_folder, 'valid', 'images'
    )
    parameters['output']['output_yolo_format_valid_images_folder'] = output_yolo_format_valid_images_folder
    Utils.create_directory(output_yolo_format_valid_images_folder)

    output_yolo_format_valid_labels_folder = os.path.join(
        output_yolo_format_folder, 'valid', 'labels'
    )
    parameters['output']['output_yolo_format_valid_labels_folder'] = output_yolo_format_valid_labels_folder
    Utils.create_directory(output_yolo_format_valid_labels_folder)

    output_yolo_format_valid_bbox_folder = os.path.join(
        output_yolo_format_folder, 'valid', 'bbox'
    )
    parameters['output']['output_yolo_format_valid_bbox_folder'] = output_yolo_format_valid_bbox_folder
    Utils.create_directory(output_yolo_format_valid_bbox_folder)

    output_yolo_format_test_images_folder = os.path.join(
        output_yolo_format_folder, 'test', 'images'
    )
    parameters['output']['output_yolo_format_test_images_folder'] = output_yolo_format_test_images_folder
    Utils.create_directory(output_yolo_format_test_images_folder)

    output_yolo_format_test_labels_folder = os.path.join(
        output_yolo_format_folder, 'test', 'labels'
    )
    parameters['output']['output_yolo_format_test_labels_folder'] = output_yolo_format_test_labels_folder
    Utils.create_directory(output_yolo_format_test_labels_folder)

    output_yolo_format_test_bbox_folder = os.path.join(
        output_yolo_format_folder, 'test', 'bbox'
    )
    parameters['output']['output_yolo_format_test_bbox_folder'] = output_yolo_format_test_bbox_folder
    Utils.create_directory(output_yolo_format_test_bbox_folder)


    # setting output folder for Pascal VOC annotations 
    output_pascal_voc_format_folder = os.path.join(
        output_base_folder,
        parameters['output']['output_pascal_voc_format_folder'],
    )
    parameters['output']['output_pascal_voc_format_folder'] = output_pascal_voc_format_folder
    Utils.remove_directory(output_pascal_voc_format_folder)
    Utils.create_directory(output_pascal_voc_format_folder)
    
    output_pascal_voc_format_train_folder = os.path.join(
        output_pascal_voc_format_folder, 'train'
    )
    parameters['output']['output_pascal_voc_format_train_folder'] = output_pascal_voc_format_train_folder
    Utils.create_directory(output_pascal_voc_format_train_folder)

    output_pascal_voc_format_train_bbox_folder = os.path.join(
        output_pascal_voc_format_folder, 'train', 'bbox'
    )
    parameters['output']['output_pascal_voc_format_train_bbox_folder'] = output_pascal_voc_format_train_bbox_folder
    Utils.create_directory(output_pascal_voc_format_train_bbox_folder)

    output_pascal_voc_format_valid_folder = os.path.join(
        output_pascal_voc_format_folder, 'valid'
    )
    parameters['output']['output_pascal_voc_format_valid_folder'] = output_pascal_voc_format_valid_folder
    Utils.create_directory(output_pascal_voc_format_valid_folder)

    output_pascal_voc_format_valid_bbox_folder = os.path.join(
        output_pascal_voc_format_folder, 'valid', 'bbox'
    )
    parameters['output']['output_pascal_voc_format_valid_bbox_folder'] = output_pascal_voc_format_valid_bbox_folder
    Utils.create_directory(output_pascal_voc_format_valid_bbox_folder)

    output_pascal_voc_format_test_folder = os.path.join(
        output_pascal_voc_format_folder, 'test'
    )
    parameters['output']['output_pascal_voc_format_test_folder'] = output_pascal_voc_format_test_folder
    Utils.create_directory(output_pascal_voc_format_test_folder)

    output_pascal_voc_format_test_bbox_folder = os.path.join(
        output_pascal_voc_format_folder, 'test', 'bbox'
    )
    parameters['output']['output_pascal_voc_format_test_bbox_folder'] = output_pascal_voc_format_test_bbox_folder
    Utils.create_directory(output_pascal_voc_format_test_bbox_folder)


def process_image_annotations(parameters):

    # getting sheet list with the predictions
    # prediction_filenames = Utils.get_files_with_extensions(parameters['processing']['input_full_predictions_folder'], '.xlsx')
    image_filenames = Utils.get_files_with_extensions(parameters['input']['dataset_folder'], '.jpg')
    input_path = parameters['input']['dataset_folder']
    print(f'len(image_filenames): {len(image_filenames)}')
    # print(f'image_filenames: {image_filenames}')
    print(f'')
    print(f'train_percentage: {parameters["input"]["train_percentage"]}')
    print(f'valid_percentage: {parameters["input"]["valid_percentage"]}')
    print(f'test_percentage: {parameters["input"]["test_percentage"]}')

    # splitting the image dataset into train, valid, and test sets
    train_image_filenames, valid_image_filenames, test_image_filenames = split_image_dataset(image_filenames, 
                                                                                             parameters["input"]["train_percentage"], 
                                                                                             parameters["input"]["valid_percentage"], 
                                                                                             parameters["input"]["test_percentage"])
    print(f'len(train_image_filenames): {len(train_image_filenames)}')
    print(f'len(valid_image_filenames): {len(valid_image_filenames)}')
    print(f'len(test_image_filenames): {len(test_image_filenames)}')
    print(f'total: {len(train_image_filenames) + len(valid_image_filenames) + len(test_image_filenames)} ')


    # converting annotations to YOLO format 
    convert_yolo_format(parameters, train_image_filenames, valid_image_filenames, test_image_filenames)

    # converting annotations to Pascal VOC format 
    convert_pascal_voc_format(parameters, train_image_filenames, valid_image_filenames, test_image_filenames)
    


def split_image_dataset(image_filenames, train_prcentage, valid_percentage, test_percentage):

    # shuffling the image list
    random.shuffle(image_filenames)

    # splitting the image list into train, valid, and test sets
    total_images = len(image_filenames)
    train_size = int(train_prcentage * total_images)
    valid_size = int(valid_percentage * total_images)

    train_images = image_filenames[:train_size]
    valid_images = image_filenames[train_size:train_size + valid_size]
    test_images = image_filenames[train_size + valid_size:]

    return train_images, valid_images, test_images


def convert_yolo_format(parameters, train_image_filenames, valid_image_filenames, test_image_filenames):

    print(f'')
    print(f'Convert annotations in supervisely format to YOLO format and creating bounding box images')
    print(f'')
    print(f'len(train_image_filenames): {len(train_image_filenames)}')
    print(f'len(valid_image_filenames): {len(valid_image_filenames)}')
    print(f'len(test_image_filenames): {len(test_image_filenames)}')
    print(f'')

    # defining summary dictionary for bounding box images statistics
    raw_swm_dataset_summary_dic = {
        "train": {},
        "valid": {},
        "test": {},
    }

    train_image_bboxes_summary_dic = convert_image_annotations_to_yolo_format(train_image_filenames, 
                       parameters['input']['dataset_folder'], 
                       parameters['input']['supervisely_classes'],  
                       parameters['output']['output_yolo_format_train_images_folder'], 
                       parameters['output']['output_yolo_format_train_labels_folder'],
                       parameters['output']['output_yolo_format_train_bbox_folder'], 
                       parameters['input']['thickness'],
                       parameters['input']['font_scale'])
    raw_swm_dataset_summary_dic["train"] = train_image_bboxes_summary_dic

    valid_image_bboxes_summary_dic = convert_image_annotations_to_yolo_format(valid_image_filenames, 
                       parameters['input']['dataset_folder'], 
                       parameters['input']['supervisely_classes'],  
                       parameters['output']['output_yolo_format_valid_images_folder'], 
                       parameters['output']['output_yolo_format_valid_labels_folder'],
                       parameters['output']['output_yolo_format_valid_bbox_folder'], 
                       parameters['input']['thickness'],
                       parameters['input']['font_scale'])
    raw_swm_dataset_summary_dic["valid"] = valid_image_bboxes_summary_dic

    test_image_bboxes_summary_dic = convert_image_annotations_to_yolo_format(test_image_filenames, 
                       parameters['input']['dataset_folder'], 
                       parameters['input']['supervisely_classes'],  
                       parameters['output']['output_yolo_format_test_images_folder'], 
                       parameters['output']['output_yolo_format_test_labels_folder'],
                       parameters['output']['output_yolo_format_test_bbox_folder'], 
                       parameters['input']['thickness'],
                       parameters['input']['font_scale'])
    raw_swm_dataset_summary_dic["test"] = test_image_bboxes_summary_dic

    # saving summary of bounding box images into a JSON file
    path_and_filename_summary = os.path.join(
        parameters["output"]["output_base_folder"],
        'raw-swm-dataset-yolo-bounding-box-statistics.json'
    )
    with open(path_and_filename_summary, 'w') as out_f:
        json.dump(raw_swm_dataset_summary_dic, out_f, indent=2)

    # saving summary of bounding box images into an Excel file
    save_excel_file(raw_swm_dataset_summary_dic, path_and_filename_summary)


def convert_pascal_voc_format(parameters, train_image_filenames, valid_image_filenames, test_image_filenames):

    print(f'')
    print(f'Convert annotations in supervisely format to Pascal VOC format and creating bounding box images')
    print(f'')
    print(f'len(train_image_filenames): {len(train_image_filenames)}')
    print(f'len(valid_image_filenames): {len(valid_image_filenames)}')
    print(f'len(test_image_filenames): {len(test_image_filenames)}')
    print(f'')
  
    # defining summary dictionary for bounding box images statistics
    raw_swm_dataset_summary_dic = {
        "train": {},
        "valid": {},
        "test": {},
    }

    train_image_bboxes_summary_dic = convert_image_annotations_to_pascal_voc_format(train_image_filenames, 
                       parameters['input']['dataset_folder'], 
                       parameters['input']['supervisely_classes'],  
                       parameters['output']['output_pascal_voc_format_train_folder'], 
                       parameters['output']['output_pascal_voc_format_train_folder'],
                       parameters['output']['output_pascal_voc_format_train_bbox_folder'], 
                       parameters['input']['thickness'],
                       parameters['input']['font_scale'])
    raw_swm_dataset_summary_dic["train"] = train_image_bboxes_summary_dic

    valid_image_bboxes_summary_dic = convert_image_annotations_to_pascal_voc_format(valid_image_filenames, 
                       parameters['input']['dataset_folder'], 
                       parameters['input']['supervisely_classes'],  
                       parameters['output']['output_pascal_voc_format_valid_folder'], 
                       parameters['output']['output_pascal_voc_format_valid_folder'],
                       parameters['output']['output_pascal_voc_format_valid_bbox_folder'], 
                       parameters['input']['thickness'],
                       parameters['input']['font_scale'])
    raw_swm_dataset_summary_dic["valid"] = valid_image_bboxes_summary_dic

    test_image_bboxes_summary_dic = convert_image_annotations_to_pascal_voc_format(test_image_filenames, 
                       parameters['input']['dataset_folder'], 
                       parameters['input']['supervisely_classes'],  
                       parameters['output']['output_pascal_voc_format_test_folder'], 
                       parameters['output']['output_pascal_voc_format_test_folder'],
                       parameters['output']['output_pascal_voc_format_test_bbox_folder'], 
                       parameters['input']['thickness'],
                       parameters['input']['font_scale'])
    raw_swm_dataset_summary_dic["test"] = test_image_bboxes_summary_dic

    # saving summary of bounding box images into a JSON file
    path_and_filename_summary = os.path.join(
        parameters["output"]["output_base_folder"],
        'raw-swm-dataset-pascal-voc-bounding-box-statistics.json'
    )
    with open(path_and_filename_summary, 'w') as out_f:
        json.dump(raw_swm_dataset_summary_dic, out_f, indent=2)

    # saving summary of bounding box images into an Excel file
    save_excel_file(raw_swm_dataset_summary_dic, path_and_filename_summary)


def convert_image_annotations_to_yolo_format(set_image_filenames, input_dataset_folder, input_supervisely_classes, 
                                             output_images_folder, output_labels_folder, output_bboxes_folder, 
                                             thickness, font_scale):

    print(f'')
    print(f'Set: {output_images_folder}')
    print(f'len(set_image_filenames): {len(set_image_filenames)}')
    print(f'')
    # statistics of bounding box images summary
    image_bboxes_summary_dic = {
        "images": {},
    }

    # loop all image filenames to convert annotations and create bounding box images
    for image_filename in set_image_filenames:

        print(f'Set: {output_images_folder} - {image_filename}')

        # reading the original image 
        path_original_image = input_dataset_folder
        image = ImageUtils.read_image(image_filename, path_original_image)

        # saving original image in output folder for YOLO format
        output_image_filename = os.path.join(output_images_folder, image_filename)
        ImageUtils.save_image(output_image_filename, image)

        # getting supervisely annotation of the image
        supervisely_annotation_filename = image_filename.replace('.jpg', '.jpg.json')
        image_supervisely_annotation = get_supervisely_annotations(input_dataset_folder, supervisely_annotation_filename, input_supervisely_classes)

        # merge "Imature Sclerotium" and "White Mold" into "White Mold" class and label "5"
        image_supervisely_annotation = merge_annotations_two_classes_into_one(image_supervisely_annotation, 
                                                                              "Imature Sclerotium", "White Mold", 
                                                                              "Imature Sclerotium and White Mold", 90000001)
        
        # saving annotations file in YOLO format
        image_annotation_yolo_filename = image_supervisely_annotation.image_name + '.txt'
        path_and_filename_image_annotation_yolo = os.path.join(output_labels_folder, image_annotation_yolo_filename)
        yolo_annotations_text, _, _, _, _, _ = image_supervisely_annotation.get_annotation_in_yolo_v5_pytorch_format(
            image_supervisely_annotation.height, image_supervisely_annotation.width)
        Utils.save_text_file(path_and_filename_image_annotation_yolo, yolo_annotations_text, NEW_FILE)

        # reading YOLO annotation to draw bounding boxes in the image
        path_and_filename_yolo_annotation = os.path.join(output_labels_folder, image_annotation_yolo_filename)
        image_annotations = ImageAnnotation()
        height = image_supervisely_annotation.height
        width  = image_supervisely_annotation.width
        image_annotations.get_annotation_file_in_yolo_v5_format(path_and_filename_yolo_annotation, input_supervisely_classes, height, width)

        # creating new image from original image with the annotated bounding boxes
        bbox_image = image.copy()
        bbox_image = create_bbox_image(bbox_image, image_annotations, thickness, font_scale)
        output_bboxes_image_filename = os.path.join(output_bboxes_folder, image_filename.replace('.jpg', '-bboxes.jpg'))
        ImageUtils.save_image(output_bboxes_image_filename, bbox_image)

        # computing statistics of bounding box images summary
        compute_statistics_of_bounding_box_images_summary(image_bboxes_summary_dic, image_filename, image_annotations)

    # returning statistics of bounding box images summary
    return image_bboxes_summary_dic


def convert_image_annotations_to_pascal_voc_format(set_image_filenames, input_dataset_folder, input_supervisely_classes, 
                                                   output_images_folder, output_labels_folder, output_bboxes_folder, 
                                                   thickness, font_scale):

    print(f'')
    print(f'Set: {output_images_folder}')
    print(f'len(set_image_filenames): {len(set_image_filenames)}')
    print(f'')
    # statistics of bounding box images summary
    image_bboxes_summary_dic = {
        "images": {},
    }

    # loop all image filenames to convert annotations and create bounding box images
    for image_filename in set_image_filenames:

        print(f'Set: {output_images_folder} - {image_filename}')

        # reading the original image 
        path_original_image = input_dataset_folder
        image = ImageUtils.read_image(image_filename, path_original_image)

        # saving original image in output folder for YOLO format
        output_image_filename = os.path.join(output_images_folder, image_filename)
        ImageUtils.save_image(output_image_filename, image)

        # getting supervisely annotation of the image
        supervisely_annotation_filename = image_filename.replace('.jpg', '.jpg.json')
        image_supervisely_annotation = get_supervisely_annotations(input_dataset_folder, supervisely_annotation_filename, input_supervisely_classes)

        # merge "Imature Sclerotium" and "White Mold" into "White Mold" class and label "5"
        image_supervisely_annotation = merge_annotations_two_classes_into_one(image_supervisely_annotation, 
                                                                              "Imature Sclerotium", "White Mold", 
                                                                              "Imature Sclerotium and White Mold", 90000001)
        
        # saving annotations file in YOLO format
        image_annotation_pascal_voc_filename = image_supervisely_annotation.image_name + '.xml'
        path_and_filename_image_annotation_pascal_voc = os.path.join(output_labels_folder, image_annotation_pascal_voc_filename)
        pascal_voc_annotations_text = image_supervisely_annotation.get_annotation_in_voc_pascal_format()
        Utils.save_text_file(path_and_filename_image_annotation_pascal_voc, pascal_voc_annotations_text, NEW_FILE)

        # reading Pascal VOC annotation to draw bounding boxes in the image
        path_and_filename_pascal_voc_annotation = os.path.join(output_labels_folder, image_annotation_pascal_voc_filename)
        image_annotations = ImageAnnotation()
        height = image_supervisely_annotation.height
        width  = image_supervisely_annotation.width
        image_annotations.get_annotation_file_in_voc_pascal_format(path_and_filename_pascal_voc_annotation)

        # creating new image from original image with the annotated bounding boxes
        bbox_image = image.copy()
        bbox_image = create_bbox_image(bbox_image, image_annotations, thickness, font_scale)
        output_bboxes_image_filename = os.path.join(output_bboxes_folder, image_filename.replace('.jpg', '-bboxes.jpg'))
        ImageUtils.save_image(output_bboxes_image_filename, bbox_image)

        # computing statistics of bounding box images summary
        compute_statistics_of_bounding_box_images_summary(image_bboxes_summary_dic, image_filename, image_annotations)

    # returning statistics of bounding box images summary
    return image_bboxes_summary_dic


def get_supervisely_annotations(input_supervisely_annotation_path, supervisely_annotation_filename, supervisely_classes):

    # getting suprvisely annotation of one image
    path_and_filename_image_annotation = os.path.join(input_supervisely_annotation_path, supervisely_annotation_filename)

    # reading file with class names in json format
    with open(path_and_filename_image_annotation) as file:

        # getting json annotation
        annotation_json = json.load(file)
        # print(json.dumps(annotation_json, indent=4))

        # creating image annotation object 
        image_annotation = ImageAnnotation()

        # setting annotation fields
        image_filename = supervisely_annotation_filename.replace('.json', '').replace('.jpg', '').replace('.jpeg', '')
        image_filename_with_extension = supervisely_annotation_filename.replace('.json', '')
        supervisely_annotation_file_with_dataset_folder = supervisely_annotation_filename
        image_annotation.set_annotation_fields_in_supervisely_format(
            image_filename,
            image_filename_with_extension,
            supervisely_annotation_file_with_dataset_folder,                   
            annotation_json,
            supervisely_classes,
            input_supervisely_annotation_path
        )


        # # merging class labels into one class label 
        # if parameters['input']['merging_classes']['active']:
        #     image_annotation.merge_classes_in_bounding_boxes(
        #         parameters['input']['merging_classes']['origin_classes'],
        #         parameters['input']['merging_classes']['target_class'],
        #         parameters['input']['merging_classes']['target_class_id'],
        #     )                  

        # image_annotation.set_annotation_fields_in_supervisely_format(
        #     image_filename,
        #     image_filename_with_extension,
        #     supervisely_annotation_file,                   
        #     annotation_json,
        #     supervisely_classes,
        #     dataset_folder,
        #     image_filename_selected_to_crop,
        #     annotation_filename_selected_to_crop
        # )

    # # adding image annotations if exist
    # if (len(image_annotation.bounding_boxes) == 0):
    #     number_of_images_with_no_annotations += 1
    #     logging_info(f'Image with no annotation: {image_annotation.image_name_with_extension}' + \
    #                     f' {image_annotation.original_image_folder}')
    #     return 
    # else:   
    #     # adding annotation              
    #     images_with_annotations.append(image_annotation)

    # copying image and annotation files
    # logging_info(f'image_filename_with_extension: {image_filename_with_extension}')
    # logging_info(f'image_filename_selected_to_crop: {image_filename_selected_to_crop}')
    # logging_info(f'supervisely_annotation_file: {supervisely_annotation_file}')
    # logging_info(f'annotation_filename_selected_to_crop: {annotation_filename_selected_to_crop}')
    # Utils.copy_file(image_filename_to_copy,
    #                 input_supervisely_image_path,
    #                 image_filename_with_extension,
    #                 parameters['results']['all_images'])            
    # Utils.copy_file(supervisely_annotation_filename_to_copy,
    #                 input_supervisely_annotation_path,
    #                 supervisely_annotation_file_with_dataset_folder,
    #                 parameters['results']['all_images'])

    # updating numbe of images at same size (height and width)
    # update_statistics_of_image_size(image_annotation, processing_statistics)

    # returning image annotation object
    return image_annotation

def merge_annotations_two_classes_into_one(supervisely_annotations, first_class_title, second_class_title, target_class_title, target_class_id):

    # looping bounding boxes to merge classes
    for bounding_box in supervisely_annotations.bounding_boxes:
        # merging classes into one class label 
        if bounding_box.class_title in [first_class_title, second_class_title]:
            bounding_box.class_title = target_class_title
            bounding_box.class_id = target_class_id
            # print(f'bounding_box: {bounding_box.to_string()}')
            # print(f'bounding_box.class_title: {bounding_box.class_title}   bounding_box.class_id: {bounding_box.class_id}')
            # print(f'')

    # returning new annotations with merged classes
    return supervisely_annotations


def create_bbox_image(image, annotations, thickness, font_scale):
    
    # looping bounding boxes to draw in the image
    for bounding_box in annotations.bounding_boxes:
        # adjusting merged class title 
        if "Imature Sclerotium and White Mold" in bounding_box.class_title:
            bounding_box.class_title = "White Mold"

        # setting bounding box border background color 
        bgrBoxColor = BGRBOXCOLOR_BLACK
        if "Apothecium" in bounding_box.class_title:        bgrBoxColor = APOTHECIUM_COLOR 
        if "Mature Sclerotium" in bounding_box.class_title: bgrBoxColor = MATURE_SCLEROTIUM_COLOR
        if "White Mold" in bounding_box.class_title:        bgrBoxColor = WHITE_MOLD_COLOR

        # drawing bounding box in the image
        image = ImageUtils.draw_bounding_box(image, 
                                             bounding_box.lin_point1, bounding_box.col_point1,
                                             bounding_box.lin_point2, bounding_box.col_point2,
                                             bgrBoxColor, thickness, bounding_box.class_title, font_scale)
        
    # returning new image with bounding boxes drawn
    return image

def compute_statistics_of_bounding_box_images_summary(image_bboxes_summary_dic, image_filename, image_annotations):

    # initializing image filename in the summary dictionary if not exist
    if image_filename not in image_bboxes_summary_dic["images"]:
        image_bboxes_summary_dic["images"][image_filename] = {}

    # counting bounding boxes per class title 
    for bounding_box in image_annotations.bounding_boxes:
        if bounding_box.class_title not in image_bboxes_summary_dic["images"][image_filename]:
            image_bboxes_summary_dic["images"][image_filename][bounding_box.class_title] = 1
        else:
            image_bboxes_summary_dic["images"][image_filename][bounding_box.class_title] += 1


def save_excel_file(raw_swm_dataset_summary_dic, path_and_filename_summary):

    summary_datatype_dic = {
        "train": {
            "Apothecium": 0,
            "Mature Sclerotium": 0,
            "White Mold": 0,
        },
        "valid": {
            "Apothecium": 0,
            "Mature Sclerotium": 0,
            "White Mold": 0,
        },
        "test": {
            "Apothecium": 0,
            "Mature Sclerotium": 0,
            "White Mold": 0,
        },
    }

    # initializing list of rows for the dataframe
    class_titles = {
        "Apothecium": 2,
        "Mature Sclerotium": 3,
        "White Mold": 4,
    }

    rows = []
    for dataset_type, dataset_data in raw_swm_dataset_summary_dic.items():
        if dataset_data is None or "images" not in dataset_data:    
            continue
        for image_filename, data in dataset_data["images"].items():
            # initializing new row with image filename and zeros for all class titles
            row = [dataset_type] + [image_filename] + [0] * len(class_titles)        
            for class_title, count in data.items():
                row[class_titles[class_title]] += count

                # adding counts to the summary dictionary for dataset type
                summary_datatype_dic[dataset_type][class_title] += count

            # adding row to the list of rows
            rows.append(row)

    # creating dataframe from list of rows
    details_header = ["dataset_type", "image_filename", "Apothecium", "Mature Sclerotium", "White Mold"]
    details_df = pd.DataFrame(rows, columns=details_header)

    # initializing summary list for dataset type 
    rows_summary = []
    for dataset_type, class_counts in summary_datatype_dic.items():
        row_summary = [dataset_type] + [class_counts["Apothecium"], class_counts["Mature Sclerotium"], class_counts["White Mold"]]
        rows_summary.append(row_summary)

    # creating dataframe from list of rows
    summary_header = ["dataset_type", "Apothecium", "Mature Sclerotium", "White Mold"]
    summary_df = pd.DataFrame(rows_summary, columns=summary_header)

    # # totalizing all rows and columns for the summary dataframe
    # totals = summary_df.iloc[0:].sum(numeric_only=True)
    # totals["dataset_type"] = "TOTAL"
    # summary_df = pd.concat([summary_df, totals.to_frame().T], ignore_index=True)

    # # totalize all columns for each row in the summary dataframe
    # summary_df['TOTAL'] = summary_df.select_dtypes(include='number').sum(axis=1)



    # Colunas numéricas
    cols = ['Apothecium', 'Mature Sclerotium', 'White Mold']

    # 1. Criar coluna TOTAL (soma por linha)
    summary_df['TOTAL'] = summary_df[cols].sum(axis=1)

    # 2. Criar linha TOTAL (soma por coluna)
    total_row = summary_df[cols + ['TOTAL']].sum()
    total_row['dataset_type'] = 'TOTAL'

    # 3. Adicionar ao DataFrame
    summary_df = pd.concat([summary_df, pd.DataFrame([total_row])], ignore_index=True)


    # # totalizing all columns 
    # totals = df.iloc[0:].sum(numeric_only=True)
    # totals["image_filename"] = "TOTAL"
    # df = pd.concat([df, totals.to_frame().T], ignore_index=True)

    # setting the Excel file path and name
    output_excel = path_and_filename_summary.replace(".json", ".xlsx")

    # Save Excel
    # df.to_excel(output_excel, index=False)

    # Criando o arquivo com duas abas
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        details_df.to_excel(writer, sheet_name="details", index=False)



# ###########################################
# Main method
# ###########################################
if __name__ == '__main__':
    main()

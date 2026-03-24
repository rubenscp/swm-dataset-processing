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

    print(json.dumps(parameters, indent=4))

    # arranging paths and folders according to OS running
    arrange_paths_and_folders_according_to_os_running(parameters, args.os)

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

    # setting input predictions folder according to OS running
    # input_full_predictions_folder = os.path.join(
    #     parameters['processing']['research_root_folder'],
    #     parameters['input']['dataset_name'],
    #     parameters['input']['input_predictions_folder'],
    # )
    # parameters['processing']['input_full_predictions_folder'] = input_full_predictions_folder

    # setting output bounding box images folder 
    # if parameters['input']['draw_gt_bboxes'] and parameters['input']['draw_pred_bboxes']:
    #     output_bbox_images_folder_complement = parameters['output']['output_bbox_images_folder'] + "-gt+pred"
    # elif parameters['input']['draw_gt_bboxes']:
    #     output_bbox_images_folder_complement = parameters['output']['output_bbox_images_folder'] + "-gt"
    # elif parameters['input']['draw_pred_bboxes']:
    #     output_bbox_images_folder_complement = parameters['output']['output_bbox_images_folder'] + "-pred"
    # else:
    #     output_bbox_images_folder_complement = parameters['output']['output_bbox_images_folder'] + "-no-bboxes"

    # output_bbox_images_folder = os.path.join(
    #     parameters['processing']['research_root_folder'],
    #     parameters['input']['dataset_name'],
    #     output_bbox_images_folder_complement,
    # )
    # parameters['processing']['output_bbox_images_folder'] = output_bbox_images_folder
    # Utils.create_directory(output_bbox_images_folder)

def process_image_annotations(parameters):

    # getting sheet list with the predictions
    # prediction_filenames = Utils.get_files_with_extensions(parameters['processing']['input_full_predictions_folder'], '.xlsx')
    supervisely_annotation_filenames = Utils.get_files_with_extensions(parameters['input']['dataset_folder'], '.jpg.json')
    print(f'len(prediction_filenames): {len(supervisely_annotation_filenames)}')
    # print(f'prediction_filenames: {prediction_filenames}')
    print(f'')

    # # setting image bounding boxes summary dictionary
    # image_bboxes_summary_dic = {
    #     "dataset_name": parameters['input']['dataset_name'],
    #     "images": {},
    # }

    # image_by_detectors_summary_dic = {
    #     "dataset_name": parameters['input']['dataset_name'],
    #     "images": {},
    # }


    for supervisely_annotation_filename in supervisely_annotation_filenames:
        print(f'')
        print(f'annotation_file: {supervisely_annotation_filename}')
        image_supervisely_annotation = get_supervisely_annotations(parameters['input']['dataset_folder'], 
                                                       supervisely_annotation_filename, 
                                                       parameters['input']['supervisely_classes'])
        print(f'image_supervisely_annotation.to_string(): {image_supervisely_annotation.to_string()}')

        # creating and saving annotations in YOLO format
        
        exit()



    # looping one prediction file for each sheet in the Excel file
    for prediction_filename in supervisely_annotation_filenames:
        # do not consider temporary Excel files
        if "~$" in prediction_filename:
            continue

        print(f'')
        print(f'prediction_file: {prediction_filename}')

        # creating output folder 
        output_folder = prediction_filename.replace("_image_bounding_boxes.xlsx", "")
        output_bbox_images_one_prediction_file_folder = os.path.join(
            parameters['processing']['output_bbox_images_folder'],
            output_folder,
        )
        print(f'output_bbox_images_one_prediction_file_folder: {output_bbox_images_one_prediction_file_folder}')
        Utils.remove_directory(output_bbox_images_one_prediction_file_folder)
        Utils.create_directory(output_bbox_images_one_prediction_file_folder)

        # creating specif folders for TP, FP, and FN images
        output_bbox_images_folder_tp = os.path.join(output_bbox_images_one_prediction_file_folder, 'all') 
        Utils.create_directory(output_bbox_images_folder_tp)
        output_bbox_images_folder_tp = os.path.join(output_bbox_images_one_prediction_file_folder, 'tp') 
        Utils.create_directory(output_bbox_images_folder_tp)
        output_bbox_images_folder_fp = os.path.join(output_bbox_images_one_prediction_file_folder, 'fp') 
        Utils.create_directory(output_bbox_images_folder_fp)
        output_bbox_images_folder_fn = os.path.join(output_bbox_images_one_prediction_file_folder, 'fn') 
        Utils.create_directory(output_bbox_images_folder_fn)
        output_bbox_images_folder_tp_fp = os.path.join(output_bbox_images_one_prediction_file_folder, 'tp+fp') 
        Utils.create_directory(output_bbox_images_folder_tp_fp)
        output_bbox_images_folder_tp_fn = os.path.join(output_bbox_images_one_prediction_file_folder, 'tp+fn') 
        Utils.create_directory(output_bbox_images_folder_tp_fn)
        output_bbox_images_folder_fp_fn = os.path.join(output_bbox_images_one_prediction_file_folder, 'fp+fn') 
        Utils.create_directory(output_bbox_images_folder_fp_fn)
        output_bbox_images_folder_tp_fp_fn = os.path.join(output_bbox_images_one_prediction_file_folder, 'tp+fp+fn') 
        Utils.create_directory(output_bbox_images_folder_tp_fp_fn)
        
        # create bounding box images from the one prediction list 
        create_bbox_images_for_predictions(parameters, prediction_filename, output_bbox_images_one_prediction_file_folder,
                                           image_bboxes_summary_dic, image_by_detectors_summary_dic)
        

    # saving summary of bounding box images into a JSON file
    path_and_filename_summary = os.path.join(
        parameters['processing']['output_bbox_images_folder'],
        parameters['input']['dataset_name'] + "-summary-bounding-box-images.json"
    )
    with open(path_and_filename_summary, "w") as out_f:
            json.dump(image_bboxes_summary_dic, out_f, indent=2)

    # saving summary of bounding box images into an Excel file
    save_excel_file(image_bboxes_summary_dic, path_and_filename_summary)



def get_supervisely_annotations(input_supervisely_annotation_path, supervisely_annotation_filename, supervisely_classes):

    print(f'input_supervisely_annotation_path: {input_supervisely_annotation_path}')
    print(f'annotation_filename: {supervisely_annotation_filename}')

    # getting suprvisely annotation of one image
    path_and_filename_image_annotation = os.path.join(input_supervisely_annotation_path, 
                                                        supervisely_annotation_filename)

    # reading file with class names in json format
    with open(path_and_filename_image_annotation) as file:

        # getting json annotation
        annotation_json = json.load(file)
        print(json.dumps(annotation_json, indent=4))

        # creating image annotation object 
        image_annotation = ImageAnnotation()

        # setting image name used just to copy to "all annotations folder"
        image_filename_to_copy = supervisely_annotation_filename.replace('.json', '')
        supervisely_annotation_filename_to_copy = supervisely_annotation_filename

        dataset_folder = '' 
        # setting annotation fields
        image_filename = dataset_folder + '-' + supervisely_annotation_filename.replace('.json', '').replace('.jpg', '').replace('.jpeg', '')
        image_filename_with_extension = dataset_folder + '-' + supervisely_annotation_filename.replace('.json', '')
        supervisely_annotation_file_with_dataset_folder = dataset_folder + '-' + supervisely_annotation_filename

        # setting the new name of image and annotation files to avoid duplicated name files
        # image_filename_selected_to_crop = dataset_folder + '-' + image_filename_with_extension
        # annotation_filename_selected_to_crop = dataset_folder + '-' + supervisely_annotation_file

        image_annotation.set_annotation_fields_in_supervisely_format(
            image_filename,
            image_filename_with_extension,
            supervisely_annotation_file_with_dataset_folder,                   
            annotation_json,
            supervisely_classes,
            dataset_folder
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


def convert_supervisely_annotations_to_yolo_format(image_supervisely_annotations, target_folder):

    # saving image in target folder 
    filename_image_yolov8 = image_supervisely_annotations.image_name + '.jpg'
    path_and_filename_image_yolov8 = os.path.join(target_folder, 'images', filename_image_yolov8)
    # ImageUtils.save_image(path_and_filename_image_yolov8, new_image)
    
    # saving annotations in target folder 
    filename_image_annotation_yolo = image_supervisely_annotations.image_name + '.txt'
    path_and_filename_image_annotation_yolo = \
        os.path.join(target_folder, 'labels', filename_image_annotation_yolo)
    yolo_v5_pytorch_format_string, \
        bbox_class_id, bbox_center_x_col, bbox_center_y_lin, bbox_height, bbox_width = \
        image_supervisely_annotations.get_annotation_in_yolo_v5_pytorch_format(image_supervisely_annotations.height, 
                                                                               image_supervisely_annotations.width)
    Utils.save_text_file(path_and_filename_image_annotation_yolo, 
                         yolo_v5_pytorch_format_string, NEW_FILE)

    # adding to number of cropped images create with sucess 
    # number_of_sucess += 1

    # drawing and saving new images with bounding box
    # if parameters['input']['draw_and_save_bounding_box']:
    #     # setting path and image filename
    #     new_image_filename_bbox_drawed = \
    #         image_supervisely_annotations.image_name + '-bbox-' + f'{bounding_box.id}' + '-drawn' + '.jpg'
    #     path_and_filename_new_image = os.path.join(
    #         bbox_target_folder, new_image_filename_bbox_drawed)
        
    #     # drawing bounding box in new image
    #     draw_and_save_bounding_box(
    #         new_image, 
    #         new_image_height, new_image_width, 
    #         str(bbox_class_id),
    #         bbox_center_x_col, bbox_center_y_lin, 
    #         bbox_height, bbox_width,
    #         path_and_filename_new_image
    #     )







def create_bbox_images_for_predictions(parameters, prediction_filename, output_bbox_images_one_prediction_file_folder, 
                                       image_bboxes_summary_dic, image_by_detectors_summary_dic):

    # possible basic colors for bounding box
    bgrBoxColor_red = [0, 0, 255]       # red
    bgrBoxColor_green = [0, 255, 0]     # green
    bgrBoxColor_blue = [255, 0, 0]      # blue
    bgrBoxColor_yellow = [0, 255, 255]  # yellow
    bgrBoxColor_cyan = [255, 255, 0]    # cyan
    bgrBoxColor_magenta = [255, 0, 255] # magenta
    bgrBoxColor_white = [255, 255, 255] # white
    bgrBoxColor_black = [0, 0, 0]       # black
    bgrBoxColor_gray = [128, 128, 128]  # gray
    bgrBoxColor_orange = [0, 165, 255]  # orange

    # setting bounding box visual configuration 
    thickness = parameters["input"]["thickness"]
    font_scale = parameters["input"]["font_scale"]

    # getting predictions list from the Excel file
    path_and_filename_predictions = os.path.join(
        parameters['processing']['input_full_predictions_folder'],
        prediction_filename,
    )
    predictions_df = pd.read_excel(path_and_filename_predictions)

    # getting image list 
    images = predictions_df["image_name"]

    # getting dataset name 
    dataset_name = parameters['input']['dataset_name']

    cont = 0
    for image_filename, group in predictions_df.groupby("image_name"):

        # incrementing counter of processed images
        cont += 1

        # initializing image status managers 
        has_tp = False
        has_fp = False
        has_fn = False
        count_bbox_tp = 0
        count_bbox_fp = 0
        count_bbox_fn = 0
        count_detector_tp = 0
        count_detector_fp = 0
        count_detector_fn = 0

        # preparing for drawing bounding boxes 
        print(f'image_filename {cont}: {image_filename}')

        # reading the original image 
        path_original_image = parameters['input']['dataset_folder']
        image = ImageUtils.read_image(image_filename, path_original_image)  

        # adding image into dictionary summary of bounding box images
        if image_filename not in image_bboxes_summary_dic["images"]:
            image_bboxes_summary_dic["images"][image_filename] = {}
        # model_name = group["model_name"].iloc[0]
        image_bboxes_summary_dic["images"][image_filename][prediction_filename] = {}        

        if image_filename not in image_by_detectors_summary_dic["images"]:
            image_by_detectors_summary_dic["images"][image_filename] = {}
        image_by_detectors_summary_dic["images"][image_filename][prediction_filename] = {}        

        # processing all predicted bounding boxes for the one image
        for _, row in group.iterrows():

            # getting preditionn details
            ground_truth_bbox = row["ground_truth_bbox"]   
            ground_truth_label = row["ground_truth_label"]   
            predicted_bbox = row["predicted_bbox"] 
            predicted_label = row["predicted_label"]   
            predicted_score = row["predicted_score"]  
            status = row["status"]  
            model_name = row["model_name"]  
            
            # drawing bounding box
            if 'target-tp' in status:
                has_tp = True
                count_bbox_tp += 1
                if parameters["input"]["draw_pred_bboxes"]:
                    draw_bounding_box(image, predicted_bbox, predicted_label, predicted_score, bgrBoxColor_green, thickness, font_scale, dataset_name)
                if parameters["input"]["draw_gt_bboxes"]:
                    draw_bounding_box(image, ground_truth_bbox, ground_truth_label, 0, bgrBoxColor_blue, thickness, font_scale, dataset_name)

            if 'target-fp' in status:
                has_fp = True
                count_bbox_fp += 1
                if parameters["input"]["draw_pred_bboxes"]:
                    draw_bounding_box(image, predicted_bbox, predicted_label, predicted_score, bgrBoxColor_red, thickness, font_scale, dataset_name)
                if parameters["input"]["draw_gt_bboxes"]:
                    draw_bounding_box(image, ground_truth_bbox, ground_truth_label, 0, bgrBoxColor_blue, thickness, font_scale, dataset_name)

            if 'err-pred-fp' in status:
                has_fp = True
                count_bbox_fp += 1
                if parameters["input"]["draw_pred_bboxes"]:
                    draw_bounding_box(image, predicted_bbox, predicted_label, predicted_score, bgrBoxColor_red, thickness, font_scale, dataset_name)

            if 'undetected-fn' in status:
                has_fn = True
                count_bbox_fn += 1
                if parameters["input"]["draw_gt_bboxes"] and not parameters["input"]["draw_pred_bboxes"]:
                    draw_bounding_box(image, ground_truth_bbox, ground_truth_label, 0, bgrBoxColor_blue, thickness, font_scale, dataset_name)
                else:
                    draw_bounding_box(image, ground_truth_bbox, ground_truth_label, 0, bgrBoxColor_magenta, thickness, font_scale, dataset_name)
            
        # adding bounding box information into dictionary summary of bounding box images
        image_bboxes_summary_dic["images"][image_filename][prediction_filename] = {
            "count_tp": count_bbox_tp,
            "count_fp": count_bbox_fp,
            "count_fn": count_bbox_fn
        }

        # setting couting of detectors per image 
        if 'model_' in prediction_filename:
            count_detector_tp += count_bbox_tp
            count_detector_fp += count_bbox_fp
            count_detector_fn += count_bbox_fn

        # adjust image filename 
        if '.png' in image_filename:
            image_filename = image_filename.replace('.png', '') + '-' + model_name + '.png'
        if '.jpg' in image_filename:
            image_filename = image_filename.replace('.jpg', '') + '-' + model_name + '.jpg'

        # path_and_filename_image = os.path.join(
        #     output_bbox_images_one_prediction_file_folder, 'all',
        #     image_filename
        # )
        # # print(f'output_bbox_images_one_prediction_file_folder: {output_bbox_images_one_prediction_file_folder}')        
        # ImageUtils.save_image(path_and_filename_image, image)
        
        # saving the same image in specific folder according to TP, FP, and FN status
        if has_tp and not has_fp and not has_fn:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "tp",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)

        if has_fp and not has_tp and not has_fn:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "fp",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)

        if has_fn and not has_tp and not has_fp:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "fn",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)

        if has_tp and has_fp and not has_fn:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "tp+fp",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)

        if has_tp and has_fn and not has_fp:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "tp+fn",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)

        if has_fp and has_fn and not has_tp:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "fp+fn",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)

        if has_tp and has_fp and has_fn:
            path_and_filename_image = os.path.join(
                output_bbox_images_one_prediction_file_folder, "tp+fp+fn",
                image_filename
            )
            ImageUtils.save_image(path_and_filename_image, image)


def draw_bounding_box(image, bbox, label, score, bgrBoxColor, thickness, font_scale, dataset_name):

    # getting the bounding box points 
    aux_bbox = ast.literal_eval(bbox)
    if 'swm-dataset' in dataset_name  or  'nc-dataset' in dataset_name:
        # for SWM dataset, the bounding box is in the format [col_point1, lin_point1, col_point2, lin_point2]
        lin_point1 = aux_bbox[1]
        col_point1 = aux_bbox[0]
        lin_point2 = aux_bbox[3]
        col_point2 = aux_bbox[2]
    else:
        # for other datasets, the bounding box is in the format [lin_point1, col_point1, lin_point2, col_point2]
        lin_point1 = aux_bbox[0]
        col_point1 = aux_bbox[1]
        lin_point2 = aux_bbox[2]
        col_point2 = aux_bbox[3]

    # creating new image to check the new coordinates of bounding box
    str_label = str(label)
    image = ImageUtils.draw_bounding_box(
        image, 
        lin_point1, col_point1, 
        lin_point2, col_point2, 
        bgrBoxColor, thickness, str_label, font_scale)


def save_excel_file(image_bboxes_summary_dic, path_and_filename_summary):

    # Collect all detectors appearing in the dataset
    detectors = set()
    for image_filename in image_bboxes_summary_dic["images"].values():
        detectors.update(image_filename.keys())
    detectors = sorted(detectors)

    rows = []

    for image_filename, detectors_data in image_bboxes_summary_dic["images"].items():
        row = {"image_filename": image_filename}

        for detector in detectors:
            tp = detectors_data.get(detector, {}).get("count_tp", 0)
            fp = detectors_data.get(detector, {}).get("count_fp", 0)
            fn = detectors_data.get(detector, {}).get("count_fn", 0)

            # resuming detector name to be more concise in the Excel file
            detector_name = detector.replace("_image_bounding_boxes.xlsx", "")

            row[f"{detector_name} TP"] = tp
            row[f"{detector_name} FP"] = fp
            row[f"{detector_name} FN"] = fn

        rows.append(row)

    # creating dataframe from list of rows
    df = pd.DataFrame(rows)

    # totalizing all columns 
    totals = df.iloc[0:].sum(numeric_only=True)
    totals["image_filename"] = "TOTAL"
    df = pd.concat([df, totals.to_frame().T], ignore_index=True)

    # setting the Excel file path and name
    output_excel = path_and_filename_summary.replace(".json", ".xlsx")

    # Save Excel
    df.to_excel(output_excel, index=False)


# ###########################################
# Main method
# ###########################################
if __name__ == '__main__':
    main()

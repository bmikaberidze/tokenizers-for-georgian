import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import torch
import evaluate
from types import SimpleNamespace
from evaluate.visualization import radar_plot

import nlpka.evaluations.storage as eval_stor

import numpy as np
from nlpka.tools.enums import ModeSE, ModelArchSE, TaskCatSE, EvalTypeSE
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

class EVALUATE:

    stor_path = common.get_module_location(eval_stor)

    keys = SimpleNamespace()
    keys.labels = 'references'
    keys.predictions = 'predictions'

    @staticmethod
    def get_compute_metrics(config, label_pad_id, metric_prefix, model_path):

        print('Get compute_metrics function...')
        print(' metric_prefix:', metric_prefix)
        print(' label_pad_id:', label_pad_id)

        task_category = config.task.category
        flatten = config.eval.flatten
        label_id_to_name = config.eval.label_id_to_name
        filter_padded = config.eval.filter_padded
        calc_confusion_matrix = getattr(config.eval, 'calc_confusion_matrix', False)
        filter_by_prefixes = tuple(config.eval.filter_by_prefixes) if config.eval.filter_by_prefixes else None

        def compute_metrics(eval_pred):
            """
            This function evaluates the performance of a model 
            by comparing its predictions against the true labels.
            """
            # Because of the preprocess_logits_for_metrics function, 
            # we get "predictions" instead of "logits" in the eval_pred tuple.
            predictions, labels = eval_pred
            # print(predictions.shape, labels.shape); exit();

            # if any of the predictions or labels is None, raise an error
            if predictions is None or labels is None:
                raise ValueError("predictions or labels are None")

            # if calc_confusion_matrix:
            #     EVALUATE.calc_confusion_matrix(predictions, labels, config, model_path)

            if flatten or filter_padded or label_id_to_name:

                if task_category in [ TaskCatSE.LANGUAGE_MODELING, TaskCatSE.TEXT_CLASSIFICATION ]:
                    predictions, labels = preproc_preds_labels(predictions, labels)

                elif task_category == TaskCatSE.TOKEN_CLASSIFICATION:
                    temp_predictions, temp_labels = [], []
                    # Run over predictions and labels sentence by sentence
                    for sent_preds, sent_labels in zip(predictions, labels):
                        sent_preds, sent_labels = preproc_preds_labels(sent_preds, sent_labels)
                        temp_predictions.append(sent_preds)
                        temp_labels.append(sent_labels)
                    predictions, labels = temp_predictions, temp_labels

            # Compute the metrics for all the metric groups
            computed_metrics = {}
            for metric_group in config.eval.metric_groups:
                metrics = evaluate.combine(metric_group.names)
                labels_key = getattr(metric_group, 'labels_key', EVALUATE.keys.labels)
                predictions_key = getattr(metric_group, 'predictions_key', EVALUATE.keys.predictions)
                metric_args = {}
                metric_args[labels_key] = labels
                metric_args[predictions_key] = predictions
                metric_args.update({k: v for sn in metric_group.args for k, v in vars(sn).items()}) if hasattr(metric_group, 'args') else None
                computed_metrics.update(metrics.compute(**metric_args))
            
            # Postprocess the computed metrics
            computed_metrics = postproc_metrics(computed_metrics)

            # prefixe the metric names with the config name
            prefixed_metrics = {f'{metric_prefix}{name}': value for name, value in computed_metrics.items()}
            
            # print(prefixed_metrics)
            # exit()
            return prefixed_metrics

        def preproc_preds_labels(predictions, labels):
            # print(predictions, labels); exit()

            if flatten:
                predictions = predictions.flatten()
                labels = labels.flatten()

            if filter_padded:
                mask = (labels != label_pad_id)
                predictions = predictions[mask]
                labels = labels[mask]

            if label_id_to_name:
                label_names = np.array(config.ds.label.names)
                predictions = label_names[predictions]
                labels = label_names[labels]

            return predictions, labels

        def postproc_metrics(computed_metrics):

            # filter the metrics by the prefixes
            if filter_by_prefixes:
                computed_metrics = {key: value for key, value in computed_metrics.items() if key.startswith(filter_by_prefixes)}
                # remove the prefix from the metric names
                for prefix in filter_by_prefixes:
                    computed_metrics = {key.replace(prefix, ''): value for key, value in computed_metrics.items()}

            return computed_metrics
        
        return compute_metrics

    @staticmethod
    def calc_confusion_matrix(predictions, true_labels, config, model_path):
        # # Flatten the lists for confusion matrix computation
        predictions = predictions.flatten()
        true_labels = true_labels.flatten()
        # Cast label names to integers if true labels are ints
        label_names = config.ds.label.names
        labels = list(range(len(label_names))) if np.issubdtype(true_labels.dtype, np.integer) else label_names
        # Compute the confusion matrix and Save the confusion matrix plot
        # print('labels:', labels, 'true_labels:', true_labels, 'predictions:', predictions)
        cm = confusion_matrix(true_labels, predictions, labels = labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(include_values=True, cmap='viridis', ax=None, xticks_rotation='horizontal')
        cm_path = f'{model_path}/confusion_matrix.png'
        plt.savefig(cm_path)
        plt.close()

    @staticmethod
    def get_preprocess_logits_for_metrics(config):
        print('Get preprocess_logits_for_metrics function...')
        pred_axis = config.eval.prediction_axis
        def preprocess_logits_for_metrics(logits, labels):
            # return logits
            """
            Shrink vocabulary size logits (class possibilities) to one prediction for each token.
            This is a workaround to avoid storing too many tensors that are not needed.
            Because the original Huggingface Trainer may have a memory leak. 
            """
            # print(logits.shape, labels.shape)
            predictions = torch.argmax(logits, dim=pred_axis)
            # print(predictions.shape, labels.shape)
            return predictions
        return preprocess_logits_for_metrics

if __name__ == '__main__':
    EVALUATE()

import pandas as pd
import numpy as np
import glob
from bs4 import BeautifulSoup, Comment
import json
import networkx as nx
from collections import defaultdict, deque, Counter
import ast
import re
import random
import multiprocessing
import pickle
import os
from copy import deepcopy
from urllib.parse import urlparse
from gensim.models import Word2Vec

# this script requires gensim, which is absent in the requirement.txt, so plz install gensim in your env
# sample data are provided in their corresponding folders (10 for each)

def get_domain(url):
    parsed = urlparse(url)
    return parsed.netloc

# get all tags and attributes 
with open('data/utility/tags_html.pickle', 'rb') as f:
    html_tag_all = pickle.load(f)
with open('data/utility/attributes_html.pickle', 'rb') as f:
    html_attr_all = pickle.load(f)
feat_vocabulary = deepcopy(html_tag_all)
feat_vocabulary.extend(['external_script', 'internal_script', 'unknown_tag', 'unknown_attr', 'title_attr', 'label_attr'] + deepcopy(html_attr_all))
feat_vocabulary.remove('script')
feat_vocabulary.sort()

# load w2v models
word2vec_tree = Word2Vec.load('data/Word2Vec_model/word2vec_dom_tree.model')
word2vec_domain = Word2Vec.load('data/Word2Vec_model/word2vec_domain_name.model')
vector_size = 32

# the following part is obsolete, but we keep it here
tags_document = ['html', 'head', 'title', 'base', 'link', 'meta', 'style', 'noscript', 'script', 'template', 'noindex'] # 0
tags_sectioning = ['body', 'article', 'section', 'nav', 'aside', 'header', 'footer', 'main', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hgroup', 'address'] # 1
tags_text = ['p', 'pre', 'blockquote', 'ol', 'ul', 'li', 'dl', 'dt', 'dd','figure', 'figcaption', 'div', 'center'] # 2
tags_inline_text = ['a', 'abbr', 'b', 'bdi', 'bdo', 'br', 'cite', 'code', 'data', 'dfn', 'em', 'i', 'kbd', 'mark', 
                    'q', 'rp', 'rt', 'ruby', 's', 'samp', 'small', 'span', 'strong', 'sub', 'sup', 'time', 'u', 'var', 'wbr'] # 3
tags_embedded = ['img', 'image', 'iframe', 'embed', 'object', 'picture', 'video', 'audio', 'track', 'source', 'map', 'area', 'canvas'] # 4
tags_script = ['script', 'noscript', 'template'] # 5
tags_forms = ['form', 'input', 'textarea', 'button', 'select', 'option', 'optgroup', 'label', 'fieldset', 'legend', 'datalist', 'output', 'meter', 'progress', 'param'] # 6
tags_table = ['table', 'caption', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td', 'col', 'colgroup'] # 7
tags_graphic = ['svg', 'animate', 'animatetransform', 'circle', 'clippath', 'defs', 'desc', 'ellipse', 'filter', 'g', 'glyph', 
                'line', 'lineargradient', 'mask', 'path', 'polygon', 'polyline', 'rect', 'stop', 'symbol', 'text', 'tspan', 'use'] # 8
tags_interactive = ['details', 'summary', 'dialog'] # 9
tags_others = ['font', 'nobr', 'cufon', 'cufontext', 'util-message', 'f', 'description', 'del', 'ins', 'h:header', 'h:section', 'other', 'yatag', 'comment'] # 10, attr is 11

dict_elem_type = {}
for elem in feat_vocabulary:
    if elem == 'external_script' or elem == 'internal_script':
        dict_elem_type[elem] = 5
    elif elem == 'unknown_tag':
        dict_elem_type[elem] = 10
    elif elem == 'unknown_attr':
        dict_elem_type[elem] = 11
    elif elem == 'title_attr':
        dict_elem_type[elem] = 11 
    elif elem == 'label_attr':
        dict_elem_type[elem] = 11
    elif elem in tags_document:
        dict_elem_type[elem] = 0
    elif elem in tags_sectioning:
        dict_elem_type[elem] = 1
    elif elem in tags_text:
        dict_elem_type[elem] = 2
    elif elem in tags_inline_text:
        dict_elem_type[elem] = 3
    elif elem in tags_embedded:
        dict_elem_type[elem] = 4
    elif elem in tags_script:
        dict_elem_type[elem] = 5
    elif elem in tags_forms:
        dict_elem_type[elem] = 6
    elif elem in tags_table:
        dict_elem_type[elem] = 7
    elif elem in tags_graphic:
        dict_elem_type[elem] = 8
    elif elem in tags_interactive:
        dict_elem_type[elem] = 9
    elif elem in tags_others:
        dict_elem_type[elem] = 10
    else:
        dict_elem_type[elem] = 11

# deal with DOM tree to get features
def parse_dom_tree(soup):
    node_features = []
    edge_index = [[], []]
    node_levels = []
    id_counter = [0]  # Use list to allow mutability inside nested scope

    def add_node(name, level, is_tag=True):
        node_id = id_counter[0]
        id_counter[0] += 1
        node_features.append([name, is_tag])
        node_levels.append(level)
        return node_id

    def traverse(node, parent_id=None, level=0):
        if isinstance(node, Comment):
            node_tag = "comment"
            node_id = add_node(node_tag, level)
            if parent_id is not None:
                edge_index[0].append(parent_id)
                edge_index[1].append(node_id)
            return

        if not hasattr(node, "name") or node.name is None:
            return  # Ignore text

        if node.name == "style":
            return  # Ignore <style> tags

        if node.name == "script":
            node_tag = "external_script" if node.get("src") else "internal_script"
        else:
            node_tag = node.name
        if node_tag not in feat_vocabulary:
            node_tag = "unknown_tag"

        node_id = add_node(node_tag, level)
        if parent_id is not None:
            edge_index[0].append(parent_id)
            edge_index[1].append(node_id)

        for attr in node.attrs:
            attr_input = deepcopy(attr)
            if attr == "title":
                attr_input = "title_attr"
            elif attr == "label":
                attr_input = "label_attr"
            if attr_input not in feat_vocabulary:
                attr_input = "unknown_attr"
            attr_node_id = add_node(attr_input, level+1, False)
            edge_index[0].append(node_id)
            edge_index[1].append(attr_node_id)

        for child in node.children:
            traverse(child, parent_id=node_id, level=level + 1)

    html_root = soup.find("html")
    traverse(html_root, parent_id=None, level=0)

    return node_features, edge_index, node_levels

# function to generate samples 
def process_file_dataset_1_2(file):
    folder = '/'.join(file.split('/')[:-1])
    if 'KnowPhish' in file:
        if (not os.path.exists(folder + '/input_url.txt')) and (not os.path.exists(folder + '/info.txt')):
            return
        else:
            try:
                with open(folder + '/input_url.txt', 'r', encoding='utf-8') as f:
                    url = f.read().strip()
            except:
                with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                    url = f.read().strip()
            domain_raw = get_domain(url)
    else:
        if not os.path.exists(folder + '/info.txt'):
            return
        else:
            if 'benign' in folder:
                with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                    url = f.read().strip()
            else:
                try:
                    with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                        dict_str = f.read()
                except:
                    with open(folder + '/info.txt', 'rb') as f:
                        dict_str = f.read()
                    dict_str = dict_str.decode('utf-8', errors='ignore').replace('\r', '').replace('\n', '')
                dict_str = eval(dict_str)
                url = dict_str['url']
            domain_raw = get_domain(url)
    if len(domain_raw) <= 0:
        return
    if '_' in domain_raw:
        domain_raw = domain_raw.replace('_', '-')
    
    domain = []
    for c in domain_raw:
        try:
            domain.append(word2vec_domain.wv[c])
        except:
            try:
                domain.append(word2vec_domain.wv[c.lower()])
            except:
                continue
    
    try:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                html_content = f.read()
        except:
            with open(file, 'rb') as f:
                html_content = f.read()
        soup = BeautifulSoup(html_content, "html.parser")
        node_features, edge_index, node_levels = parse_dom_tree(soup)
        if len(node_features) <= 10:
            return
        if len(edge_index[0]) <= 10:
            return

        sorted_indices = np.argsort(node_levels)[::-1]
        node_features_sorted = [node_features[i] for i in sorted_indices]
        old_to_new = {old_idx.item(): len(node_levels)-1-new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        edge_index_sorted = [[old_to_new[k] for k in edge_index[0]], [old_to_new[k] for k in edge_index[1]]]
        sorted_pairs = sorted(zip(edge_index_sorted[0], edge_index_sorted[1]), key=lambda x: x[1], reverse=True)
        a_sorted, b_sorted = zip(*sorted_pairs)
        edge_index_sorted = [a_sorted, b_sorted]

        node_features_final = []
        for feat in node_features_sorted:
            name = feat[0]
            try:
                feat_embedding = word2vec_tree.wv[name]
            except:
                if feat[1]:
                    feat_embedding = word2vec_tree.wv['unknown_tag']
                    name = 'unknown_tag'
                else:
                    feat_embedding = word2vec_tree.wv['unknown_attr']
                    name = 'unknown_attr'
            category = dict_elem_type[name]
            node_idx = feat_vocabulary.index(name)
            feat_final = [node_idx, category] + feat_embedding.tolist() # idx of the node name, category of the node, and the embedding of the node
            node_features_final.append(feat_final)

        node_features_final.append([len(feat_vocabulary), 12] + [-1] * vector_size) # add a dummy node (node category of 12) for domain which needs more processing
        node_features_final = np.array(node_features_final)
        edge_index_sorted = np.array(edge_index_sorted) 
        edge_index_sorted = np.append(edge_index_sorted+1, [[0], [1]], axis=1) # add the new root node
        edge_index_sorted[[0, 1]] = edge_index_sorted[[1, 0]] # [0,:] are child nodes (source) and [1,:] are parent nodes (target)
        edge_index_sorted = len(node_features_final) - 1 - edge_index_sorted

        folder = file.split('/')[-4]
        filename = file.split('/')[-2]
        folder_ = file.split('/')[-3]
        folder_label = 'benign'
        if (folder == 'KnowPhish' and folder_ == 'openphish_5000') or (folder == 'Phishpedia' and folder_ == 'phishing'):
            folder_label = 'phish'
        target_folder = 'dataset_with_domain'
        path_save = f'data/{folder}/{target_folder}/{folder_label}/{filename}.npz'
        label = 0 if folder_label == 'benign' else 1
        np.savez(
            path_save, 
            node_feature = node_features_final, 
            edge_index = edge_index_sorted, 
            label = np.array(label), 
            domain = np.array(domain),
            len_domain = np.array(len(domain))
        )
    except:
        return
    
def process_file_dataset_1_no_domain(file):
    folder = '/'.join(file.split('/')[:-1])
    if 'KnowPhish' in file:
        if (not os.path.exists(folder + '/input_url.txt')) and (not os.path.exists(folder + '/info.txt')):
            return
        else:
            try:
                with open(folder + '/input_url.txt', 'r', encoding='utf-8') as f:
                    url = f.read().strip()
            except:
                with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                    url = f.read().strip()
            domain = get_domain(url)
    else:
        if not os.path.exists(folder + '/info.txt'):
            return
        else:
            if 'benign' in folder:
                with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                    url = f.read().strip()
            else:
                try:
                    with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                        dict_str = f.read()
                except:
                    with open(folder + '/info.txt', 'rb') as f:
                        dict_str = f.read()
                    dict_str = dict_str.decode('utf-8', errors='ignore').replace('\r', '').replace('\n', '')
                dict_str = eval(dict_str)
                url = dict_str['url']
            domain = get_domain(url)
    if len(domain) <= 0:
        return
    
    try:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                html_content = f.read()
        except:
            with open(file, 'rb') as f:
                html_content = f.read()
        soup = BeautifulSoup(html_content, "html.parser")
        node_features, edge_index, node_levels = parse_dom_tree(soup)
        if len(node_features) <= 10:
            return
        if len(edge_index[0]) <= 10:
            return

        sorted_indices = np.argsort(node_levels)[::-1]
        node_features_sorted = [node_features[i] for i in sorted_indices]
        old_to_new = {old_idx.item(): len(node_levels)-1-new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        edge_index_sorted = [[old_to_new[k] for k in edge_index[0]], [old_to_new[k] for k in edge_index[1]]]
        sorted_pairs = sorted(zip(edge_index_sorted[0], edge_index_sorted[1]), key=lambda x: x[1], reverse=True)
        a_sorted, b_sorted = zip(*sorted_pairs)
        edge_index_sorted = [a_sorted, b_sorted]

        node_features_final = []
        for feat in node_features_sorted:
            name = feat[0]
            try:
                feat_embedding = word2vec_tree.wv[name]
            except:
                if feat[1]:
                    feat_embedding = word2vec_tree.wv['unknown_tag']
                    name = 'unknown_tag'
                else:
                    feat_embedding = word2vec_tree.wv['unknown_attr']
                    name = 'unknown_attr'
            category = dict_elem_type[name]
            node_idx = feat_vocabulary.index(name)
            feat_final = [node_idx, category] + feat_embedding.tolist() # idx of the node name, category of the node, and the embedding of the node
            node_features_final.append(feat_final)

        node_features_final = np.array(node_features_final)
        edge_index_sorted = np.array(edge_index_sorted) 
        edge_index_sorted[[0, 1]] = edge_index_sorted[[1, 0]]
        edge_index_sorted = len(node_features_final) - 1 - edge_index_sorted

        folder = file.split('/')[-4]
        filename = file.split('/')[-2]
        folder_ = file.split('/')[-3]
        folder_label = 'benign'
        if (folder == 'KnowPhish' and folder_ == 'openphish_5000') or (folder == 'Phishpedia' and folder_ == 'phishing'):
            folder_label = 'phish'
        target_folder = 'dataset_without_domain'
        path_save = f'data/{folder}/{target_folder}/{folder_label}/{filename}.npz'
        label = 0 if folder_label == 'benign' else 1
        np.savez(
            path_save, 
            node_feature = node_features_final, 
            edge_index = edge_index_sorted, 
            label = np.array(label), 
            num_nodes = len(node_features_final)
        )
    except:
        return

def process_file_dataset_3_no_domain(file):
    try:
        with open(file, 'r', encoding='utf-8') as f:
            html_content = f.read()
    except:
        with open(file, 'rb') as f:
            html_content = f.read()
    soup = BeautifulSoup(html_content, "html.parser")
    node_features, edge_index, node_levels = parse_dom_tree(soup)
    if len(node_features) <= 10:
        return
    if len(edge_index[0]) <= 10:
        return

    sorted_indices = np.argsort(node_levels)[::-1]
    node_features_sorted = [node_features[i] for i in sorted_indices]
    old_to_new = {old_idx.item(): len(node_levels)-1-new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    edge_index_sorted = [[old_to_new[k] for k in edge_index[0]], [old_to_new[k] for k in edge_index[1]]]
    sorted_pairs = sorted(zip(edge_index_sorted[0], edge_index_sorted[1]), key=lambda x: x[1], reverse=True)
    a_sorted, b_sorted = zip(*sorted_pairs)
    edge_index_sorted = [a_sorted, b_sorted]

    node_features_final = []
    for feat in node_features_sorted:
        name = feat[0]
        try:
            feat_embedding = word2vec_tree.wv[name]
        except:
            if feat[1]:
                feat_embedding = word2vec_tree.wv['unknown_tag']
                name = 'unknown_tag'
            else:
                feat_embedding = word2vec_tree.wv['unknown_attr']
                name = 'unknown_attr'
        category = dict_elem_type[name]
        node_idx = feat_vocabulary.index(name)
        feat_final = [node_idx, category] + feat_embedding.tolist() # idx of the node name, category of the node, and the embedding of the node
        node_features_final.append(feat_final)

    node_features_final = np.array(node_features_final)
    edge_index_sorted = np.array(edge_index_sorted) 
    edge_index_sorted[[0, 1]] = edge_index_sorted[[1, 0]] # [0,:] are child nodes (source) and [1,:] are parent nodes (target)
    edge_index_sorted = len(node_features_final) - 1 - edge_index_sorted

    filename = file.split('/')[-2]
    label = 0 if 'PhishLLM/alexa-screenshots' in file else 1
    folder_label = 'benign' if label == 0 else 'phish'
    path_save = f'data/PhishLLM/dataset_without_domain/{folder_label}/{filename}.npz'
    np.savez(
        path_save, 
        node_feature = node_features_final, 
        edge_index = edge_index_sorted, 
        label = np.array(label), 
        num_nodes = len(node_features_final),
    )
    
def process_file_fs(file):
    folder = '/'.join(file.split('/')[:-1])
    if not os.path.exists(folder + '/info.txt'):
        return
    else:
        try:
            with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                url = f.read().strip()
        except:
            try:
                with open(folder + '/info.txt', 'r', encoding='utf-8') as f:
                    dict_str = f.read()
            except:
                with open(folder + '/info.txt', 'rb') as f:
                    dict_str = f.read()
                dict_str = dict_str.decode('utf-8', errors='ignore').replace('\r', '').replace('\n', '')
            dict_str = eval(dict_str)
            url = dict_str['url']
        domain_raw = get_domain(url)
        
    if len(domain_raw) <= 0:
        return
    if '_' in domain_raw:
        domain_raw = domain_raw.replace('_', '-')
    
    domain = []
    for c in domain_raw:
        try:
            domain.append(word2vec_domain.wv[c])
        except:
            try:
                domain.append(word2vec_domain.wv[c.lower()])
            except:
                continue
    
    try:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                html_content = f.read()
        except:
            with open(file, 'rb') as f:
                html_content = f.read()
        soup = BeautifulSoup(html_content, "html.parser")
        node_features, edge_index, node_levels = parse_dom_tree(soup)
        if len(node_features) <= 10:
            return
        if len(edge_index[0]) <= 10:
            return

        sorted_indices = np.argsort(node_levels)[::-1]
        node_features_sorted = [node_features[i] for i in sorted_indices]
        old_to_new = {old_idx.item(): len(node_levels)-1-new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        edge_index_sorted = [[old_to_new[k] for k in edge_index[0]], [old_to_new[k] for k in edge_index[1]]]
        sorted_pairs = sorted(zip(edge_index_sorted[0], edge_index_sorted[1]), key=lambda x: x[1], reverse=True)
        a_sorted, b_sorted = zip(*sorted_pairs)
        edge_index_sorted = [a_sorted, b_sorted]

        node_features_final = []
        for feat in node_features_sorted:
            name = feat[0]
            try:
                feat_embedding = word2vec_tree.wv[name]
            except:
                if feat[1]:
                    feat_embedding = word2vec_tree.wv['unknown_tag']
                    name = 'unknown_tag'
                else:
                    feat_embedding = word2vec_tree.wv['unknown_attr']
                    name = 'unknown_attr'
            category = dict_elem_type[name]
            node_idx = feat_vocabulary.index(name)
            feat_final = [node_idx, category] + feat_embedding.tolist() # idx of the node name, category of the node, and the embedding of the node
            node_features_final.append(feat_final)

        node_features_final.append([len(feat_vocabulary), 12] + [-1] * vector_size) # add a dummy node (node category of 12) for domain which needs more processing
        node_features_final = np.array(node_features_final)
        edge_index_sorted = np.array(edge_index_sorted) 
        edge_index_sorted = np.append(edge_index_sorted+1, [[0], [1]], axis=1) # add the new root node
        edge_index_sorted[[0, 1]] = edge_index_sorted[[1, 0]] # [0,:] are child nodes (source) and [1,:] are parent nodes (target)
        edge_index_sorted = len(node_features_final) - 1 - edge_index_sorted

        folder = file.split('/')[2]
        filename = file.split('/')[-2]
        path_save = f'data/Field_study/{folder}/dataset/{filename}.npz'
        np.savez(
            path_save, 
            node_feature = node_features_final, 
            edge_index = edge_index_sorted, 
            label = np.array(1), 
            domain = np.array(domain),
            len_domain = np.array(len(domain))
        )
    except:
        return
    
def process_file_aa_deltaphish(file_input):
    file = file_input[0]
    url = file_input[1]
    domain_raw = get_domain(url)
    if len(domain_raw) <= 0:
        return
    if '_' in domain_raw:
        domain_raw = domain_raw.replace('_', '-')
    
    domain = []
    for c in domain_raw:
        try:
            domain.append(word2vec_domain.wv[c])
        except:
            try:
                domain.append(word2vec_domain.wv[c.lower()])
            except:
                continue
    
    try:
        with open(file, 'r', encoding='utf-8') as f:
            html_content = f.read()
    except:
        with open(file, 'rb') as f:
            html_content = f.read()
    soup = BeautifulSoup(html_content, "html.parser")
    node_features, edge_index, node_levels = parse_dom_tree(soup)
    if len(node_features) <= 10:
        return
    if len(edge_index[0]) <= 10:
        return

    sorted_indices = np.argsort(node_levels)[::-1]
    node_features_sorted = [node_features[i] for i in sorted_indices]
    old_to_new = {old_idx.item(): len(node_levels)-1-new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    edge_index_sorted = [[old_to_new[k] for k in edge_index[0]], [old_to_new[k] for k in edge_index[1]]]
    sorted_pairs = sorted(zip(edge_index_sorted[0], edge_index_sorted[1]), key=lambda x: x[1], reverse=True)
    a_sorted, b_sorted = zip(*sorted_pairs)
    edge_index_sorted = [a_sorted, b_sorted]

    node_features_final = []
    for feat in node_features_sorted:
        name = feat[0]
        try:
            feat_embedding = word2vec_tree.wv[name]
        except:
            if feat[1]:
                feat_embedding = word2vec_tree.wv['unknown_tag']
                name = 'unknown_tag'
            else:
                feat_embedding = word2vec_tree.wv['unknown_attr']
                name = 'unknown_attr'
        category = dict_elem_type[name]
        node_idx = feat_vocabulary.index(name)
        feat_final = [node_idx, category] + feat_embedding.tolist() # idx of the node name, category of the node, and the embedding of the node
        node_features_final.append(feat_final)

    node_features_final.append([len(feat_vocabulary), 12] + [-1] * vector_size) # add a dummy node (node category of 12) for domain which needs more processing
    node_features_final = np.array(node_features_final)
    edge_index_sorted = np.array(edge_index_sorted) 
    edge_index_sorted = np.append(edge_index_sorted+1, [[0], [1]], axis=1) # add the new root node
    edge_index_sorted[[0, 1]] = edge_index_sorted[[1, 0]] # [0,:] are child nodes (source) and [1,:] are parent nodes (target)
    edge_index_sorted = len(node_features_final) - 1 - edge_index_sorted

    folder_label = 'no_attack'
    if '/wa/' in file:
        folder_label = 'simple_attack'
    elif '/wa+/' in file:
        folder_label = 'advanced_attack'
    filename = file.split('/')[-1]
    path_save = f'data/SpacePhish/dataset/deltaphish/{folder_label}/{filename}.npz'
    np.savez(
        path_save, 
        node_feature = node_features_final, 
        edge_index = edge_index_sorted, 
        label = np.array(1), 
        domain = np.array(domain),
        len_domain = np.array(len(domain))
    )
    
def process_file_aa_zenodo(file_input):
    file = file_input[0]
    url = file_input[1]
    domain_raw = get_domain(url)
    if len(domain_raw) <= 0:
        return
    if '_' in domain_raw:
        domain_raw = domain_raw.replace('_', '-')
    
    domain = []
    for c in domain_raw:
        try:
            domain.append(word2vec_domain.wv[c])
        except:
            try:
                domain.append(word2vec_domain.wv[c.lower()])
            except:
                continue
    
    try:
        with open(file, 'r', encoding='utf-8') as f:
            html_content = f.read()
    except:
        with open(file, 'rb') as f:
            html_content = f.read()
    soup = BeautifulSoup(html_content, "html.parser")
    node_features, edge_index, node_levels = parse_dom_tree(soup)
    if len(node_features) <= 10:
        return
    if len(edge_index[0]) <= 10:
        return

    sorted_indices = np.argsort(node_levels)[::-1]
    node_features_sorted = [node_features[i] for i in sorted_indices]
    old_to_new = {old_idx.item(): len(node_levels)-1-new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    edge_index_sorted = [[old_to_new[k] for k in edge_index[0]], [old_to_new[k] for k in edge_index[1]]]
    sorted_pairs = sorted(zip(edge_index_sorted[0], edge_index_sorted[1]), key=lambda x: x[1], reverse=True)
    a_sorted, b_sorted = zip(*sorted_pairs)
    edge_index_sorted = [a_sorted, b_sorted]

    node_features_final = []
    for feat in node_features_sorted:
        name = feat[0]
        try:
            feat_embedding = word2vec_tree.wv[name]
        except:
            if feat[1]:
                feat_embedding = word2vec_tree.wv['unknown_tag']
                name = 'unknown_tag'
            else:
                feat_embedding = word2vec_tree.wv['unknown_attr']
                name = 'unknown_attr'
        category = dict_elem_type[name]
        node_idx = feat_vocabulary.index(name)
        feat_final = [node_idx, category] + feat_embedding.tolist() # idx of the node name, category of the node, and the embedding of the node
        node_features_final.append(feat_final)

    node_features_final.append([len(feat_vocabulary), 12] + [-1] * vector_size) # add a dummy node (node category of 12) for domain which needs more processing
    node_features_final = np.array(node_features_final)
    edge_index_sorted = np.array(edge_index_sorted) 
    edge_index_sorted = np.append(edge_index_sorted+1, [[0], [1]], axis=1) # add the new root node
    edge_index_sorted[[0, 1]] = edge_index_sorted[[1, 0]] # [0,:] are child nodes (source) and [1,:] are parent nodes (target)
    edge_index_sorted = len(node_features_final) - 1 - edge_index_sorted

    folder_label = 'no_attack'
    if 'wa_onclick_replace_href' in file:
        folder_label = 'simple_attack'
    elif 'zenodo_selected100_html_full_knowledge_htmlobjects_316' in file:
        folder_label = 'advanced_attack_1'
    elif 'zenodo_selected100_html_full_knowledge_url_shorten_mix_html_316' in file:
        folder_label = 'advanced_attack_2'
    filename = file.split('/')[-2]
    path_save = f'data/SpacePhish/dataset/zenodo/{folder_label}/{filename}.npz'
    np.savez(
        path_save, 
        node_feature = node_features_final, 
        edge_index = edge_index_sorted, 
        label = np.array(1), 
        domain = np.array(domain),
        len_domain = np.array(len(domain))
    )
    

# generate dataset for dataset 1, 2, 3
# plz download the original data from their respective sources and allocate files according to the following arrangement

# https://sites.google.com/view/phishpedia-site/home
files_html_benign_phishpedia = glob.glob('data/Phishpedia/benign/*/html.txt')
files_html_phish_phishpedia = glob.glob('data/Phishpedia/phishing/*/html.txt')

# https://github.com/imethanlee/KnowPhish?tab=readme-ov-file
files_html_benign_knowphish = glob.glob('data/KnowPhish/tranco_5000/*/html.txt')
files_html_phish_knowphish = glob.glob('data/KnowPhish/openphish_5000/*/html.txt')

# https://sites.google.com/view/dynlaphish-website AND https://sites.google.com/view/phishllm/experimental-setup-datasets?authuser=0#h.r0fy4h1fw7mq
files_html_benign_dynaphish = glob.glob('data/PhishLLM/alexa-screenshots/*/html.txt')
files_html_phish_dynaphish = glob.glob('data/PhishLLM/dynapd/*/index.html')

files_all = files_html_benign_knowphish + files_html_phish_knowphish + files_html_benign_phishpedia + files_html_phish_phishpedia
with multiprocessing.Pool(processes=40) as pool:
    pool.map(process_file_dataset_1_2, files_all)
    
files_all = files_html_benign_phishpedia + files_html_phish_phishpedia
with multiprocessing.Pool(processes=40) as pool:
    pool.map(process_file_dataset_1_no_domain, files_all)
    
files_all = files_html_benign_dynaphish + files_html_phish_dynaphish
with multiprocessing.Pool(processes=40) as pool:
    pool.map(process_file_dataset_3_no_domain, files_all)
    
# generate dataset for field study
# plz download the original data from their respective sources and allocate files according to the following arrangement
# https://sites.google.com/view/dynlaphish-website AND https://sites.google.com/view/phishllm/experimental-setup-datasets?authuser=0#h.r0fy4h1fw7mq
files_html_fs_1 = glob.glob(f'data/Field_study/DynaPhish/field_study/unzipped_dataset/*/*/html.txt')
files_html_fs_2 = glob.glob(f'data/Field_study/PhishLLM/field_study_TP_password_is_llm/*/*/html.txt')

files_all = files_html_fs_1 + files_html_fs_2
with multiprocessing.Pool(processes=40) as pool:
    pool.map(process_file_fs, files_all)

generate dataset for adversarial attack
plz download the original data from their respective sources and allocate files according to the following arrangement
https://github.com/hihey54/acsac22_spacephish

# deltaphish
json_info_raw_ori_deltaphish = 'data/SpacePhish/data_folder/deltaphish/raw/normal/deltaphish_data.json' 
with open(json_info_raw_ori_deltaphish, 'r') as f:
    info_raw_ori_deltaphish = json.load(f)
    
files_html_simple_attack_deltaphish = glob.glob('data/SpacePhish/data_folder/deltaphish/raw/wa/phish_sub_addinternallink_random/*')
files_html_simple_attack_deltaphish = [f for f in files_html_simple_attack_deltaphish if 'test.html' not in f]
files_html_advanced_attack_deltaphish = glob.glob('data/SpacePhish/data_folder/deltaphish/raw/wa+/phish_sub_html_full_knowledge_html_pbspace_316/*')

file_id_sa = [f.split('/')[-1] for f in files_html_simple_attack_deltaphish]
file_id_sa.sort()
file_id_aa = [f.split('/')[-1] for f in files_html_advanced_attack_deltaphish]
file_id_aa.sort()
assert file_id_aa == file_id_sa

url_id_needed = {}
for d in info_raw_ori_deltaphish:
    if str(d['id']) in file_id_sa:
        url_id_needed[str(d['id'])] = d['url']
        
input_no = []
path_root = 'data/SpacePhish/data_folder/deltaphish/raw/normal/HTML'
for id_ in file_id_sa:
    t = (f'{path_root}/{id_}', url_id_needed[id_])
    input_no.append(t)

input_sa = []
input_aa = []
path_root = 'data/SpacePhish/data_folder/deltaphish/raw'
for id_ in file_id_sa:
    t = (f'{path_root}/wa/phish_sub_addinternallink_random/{id_}', url_id_needed[id_])
    input_sa.append(t)
    t = (f'{path_root}/wa+/phish_sub_html_full_knowledge_html_pbspace_316/{id_}', url_id_needed[id_])
    input_aa.append(t)

files_all = input_no + input_sa + input_aa
with multiprocessing.Pool(processes=40) as pool:
    pool.map(process_file_aa_deltaphish, files_all)
    
# zenodo
def remove_www(url):
    return re.sub(r'^(https?://)?(www\.)', r'\1', url)

files_html_simple_attack_zenodo = glob.glob('data/SpacePhish/data_folder/zenodo/raw/wa_onclick_replace_href/*/page.html')
files_html_advanced_attack_zenodo = glob.glob('data/SpacePhish/data_folder/zenodo/raw/wa+/*/*/page.html')

file_id_sa = [f.split('/')[-2] for f in files_html_simple_attack_zenodo]
file_id_sa.sort()
file_id_aa = [f.split('/')[-2] for f in files_html_advanced_attack_zenodo]
file_id_aa = list(set(file_id_aa))
file_id_aa.sort()

assert file_id_aa == file_id_sa

json_file_info_zenodo = 'data/SpacePhish/data_folder/zenodo/preprocessed/normal/modified_total_features.json'
with open(json_file_info_zenodo, 'r') as f:
    info_zenodo = json.load(f)
    
url_id_needed = {}
for d in info_zenodo:
    if d['id'] in file_id_sa:
        url_id_needed[d['id']] = remove_www(d['url'])
        
input_no = []
path_root = 'data/SpacePhish/data_folder/zenodo/raw/normal'
for id_ in file_id_sa:
    t = (f'{path_root}/{id_}/page.html', url_id_needed[id_])
    input_no.append(t)

input_sa = []
input_aa_1 = []
input_aa_2 = []
path_root = 'data/SpacePhish/data_folder/zenodo/raw'
for id_ in file_id_sa:
    t = (f'{path_root}/wa_onclick_replace_href/{id_}/page.html', url_id_needed[id_])
    input_sa.append(t)
    t = (f'{path_root}/wa+/zenodo_selected100_html_full_knowledge_htmlobjects_316/{id_}/page.html', url_id_needed[id_])
    input_aa_1.append(t)
    t = (f'{path_root}/wa+/zenodo_selected100_html_full_knowledge_url_shorten_mix_html_316/{id_}/page.html', url_id_needed[id_])
    input_aa_2.append(t)

files_all = input_no + input_sa + input_aa_1 + input_aa_2
with multiprocessing.Pool(processes=40) as pool:
    pool.map(process_file_aa_zenodo, files_all)
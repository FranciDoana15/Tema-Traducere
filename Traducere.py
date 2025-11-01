import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


model_id = "microsoft/DialoGPT-medium"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16, #foloseste precizie redusa pentru a economisi memorie
    device_map="cuda" if torch.cuda.is_available() else "cpu", #selecteaza device-ul pe care ruleaza
    trust_remote_code=True # permite executarea de cod custom din repository
)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

target_language = "English"
context = {
    "context": "Some romanian tonguetwisters.",
    "tone": "Playful and fun"
}

#mesaje de sistem, instructiunea principala de traducere
system_parts = [f"Translate the user's text to {target_language}."]
for key, value in context.items():
    key_pascal = key.capitalize()
    system_parts.append(f"{key_pascal}: {value}")
system_parts.append("Provide the final translation immediately without any other text.") #instructiunea de a face doar traducerea fara text suplimentar
system_message = "\n".join(system_parts)

text_dat = """Piatra crapă capra, capra crapă piatra.
Capra neagră-n piatră sare.Piatra crapă-n patru.Crapă capul caprei negreprecum piatra crapă-n patru.
Piatra crapă capul caprei în patru, cum a crăpat şi capra piatra în patru.
Capra neagră calcă-n piatră,Piatra mare crapă-n patru.Aşa să crape capul caprei,Cum a crăpat piatra-n patru.
Capra calcă pe un clinci. Clinciul crapă capul caprei negre-n cinci.
Capra calcă piatra.Piatra crapă-n patru.Crăpa-i-ar capul capreiCum a crăpat piatra-n patru.
Saşiul stă pe şasiu şi şuşoteşte.
Şase saşi în şase saci.Oaia aia e a ei, eu i-o iau.
Bucură-te cum s-a bucurat Bucuroaia de bucuria lui Bucurel care s-a întors bucuros de la Bucureşti.
Un vultur stă pe pisc c-un pix in plisc.
O babă bălană mănâncă o banană babană.
Domnule Dudau, dä-mi doua dude din dudul dumitale de dincolo de drum!
Stanca stă-n castan ca Stan.
Şase saşi cosaş cosesc şase saci săseşti.
Şase sute şaizeci şi şase de saşi în şase sute şaizeci şi şase de saci
S-a suit capra pe piatră şi a spart-o-n patru, de s-ar sparge capul caprei ca şi piatra-n patru.
Rică nu ştia să zică rău, răţuşca, rămurică.
Eu pup poala popii, popa pupă poala mea.
Soră Sară, n-ai sărit asară să vezi carnea cum se sară?
Şapte sape late jos şi-alte şaptezeci şi şapte de sape late-n spate.
"""

messages = [
    {"role": "system", "content": system_message}, #Structureaza conversatia in formatul asteptat de model
    {"role": "user", "content": text_dat},
]

try:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
except Exception as e:
    print(f"Error with chat template: {e}")
    prompt = f"<|im_start|>system\n{system_message}<|im_end|>\n<|im_start|>user\n{text_dat}<|im_end|>\n<|im_start|>assistant\n"

#incearcă sa formateze conversatia folosind template-ul de chat al modelului
#Daca eșueaza creeaza manual un prompt folosind formatul asteptat

print("Generated prompt:")
print(prompt)
print("\n" + "="*50 + "\n") #print pentru prompt

#tokenizare si generare de text
inputs = tokenizer(prompt, return_tensors="pt").to(model.device) #tokenizarea si conversia tokenilor in tensori pytorch
input_length = inputs["input_ids"].shape[1] #calculează lungimea input-ului pentru a separa ulterior textul generat

with torch.inference_mode(): #dezactiveaza calculul gradientelor pentru eficienta
    outputs = model.generate(
        **inputs,
        max_new_tokens=512, #limiteaza textul generat la 512 tokeni
        do_sample=True,
        temperature=0.7, #controlează aleatorietatea
        pad_token_id=tokenizer.eos_token_id #foloseste token-ul de end-of-sequence pentru padding
    )

generated_tokens = outputs[0][input_length:] #extrage doar tokenii generati,exclude input-ul original
translation = tokenizer.decode(generated_tokens, skip_special_tokens=True) #decodeaza tokenii inapoi in text, sarind tokenii speciali

print("Translation:", translation)



#nu am reusit sa ii dau run pana la capat, dureaza foarte mult


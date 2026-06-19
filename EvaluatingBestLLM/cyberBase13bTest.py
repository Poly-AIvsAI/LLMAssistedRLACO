from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import time
import torch  # Import torch to check for GPU
import sys


def generate(model,tokenizer,device):
        prompt=("""
I have malware on my computer. What should I do?
""")
        #if prompt=="exit" or not prompt: break
        inputs = tokenizer(prompt, return_tensors="pt").to(device)  # Move inputs to the same device (GPU if available)
        startTime = time.time()
        with torch.no_grad():
                generate_ids = model.generate(inputs.input_ids, 
                                        use_cache=True, #Caches to avoid redundant computations - think enabled by default 
                                        early_stopping=True, #Ensure stops at EOS token (instead of continuing)
                                        max_new_tokens=30, #Number of tokens generated after the input
                                        num_beams=1, #Number of generation paths followed 
                                        #temperature=0.5, #Introduce randomness in response - way longer and not increase in quality
                                        #do_sample=True, #Similar to temperate, introduces randomness - no noticed increased in quality
                                        num_return_sequences=1 #Generate single output sequence for single input
                                        )
        tmp = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False, max_length=100)[0]
        print(tmp)
        print("Time taken: ", time.time() - startTime)


if __name__=="__main__":
    torch.cuda.empty_cache()
    # Check if GPU is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("CyberNative/CyberBase-13b")

    # Load model config with quantization explicitly disabled
    config = AutoConfig.from_pretrained("CyberNative/CyberBase-13b")
    #config.quantization_config = None  # Ensure no quantization is applied
    if hasattr(config, 'quantization_config'):
        del config.quantization_config  # Remove quantization config entirely
    # Load the model with modified config
    model = AutoModelForCausalLM.from_pretrained("CyberNative/CyberBase-13b",
        config=config,
        torch_dtype=torch.float32  # Load in full precision
    ).to(device)
    model=model.half()
    generate(model,tokenizer,device)
    torch.cuda.empty_cache()
    sys.exit(0) #Seems that there are some lingering threads. Hoping that exiting with sys will gracefully resolve these!
# # Generate text using model
# while 1:
#     prompt=input("Enter prompt: ")
#     if prompt=="exit" or not prompt: break
#     inputs = tokenizer(prompt, return_tensors="pt").to(device)  # Move inputs to the same device (GPU if available)
#     startTime = time.time()
#     with torch.no_grad():
#         generate_ids = model.generate(inputs.input_ids, use_cache=True, early_stopping=True, max_length=100, num_beams=2, num_return_sequences=1)
#     tmp = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False, max_length=100)[0]
#     print(tmp)
#     print("Time taken: ", time.time() - startTime)

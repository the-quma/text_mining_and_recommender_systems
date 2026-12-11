from pathlib import Path

from text_mining_and_recommender_systems.feature_parsers import (
    Parser,
    analog_audio_out,
    apps,
    aspect,
    audio_power,
    brand,
    brightness,
    color,
    combine,
    combo,
    const,
    contrast,
    count,
    digital_audio,
    dimensions,
    dimensions_and_weight,
    display,
    energy_star,
    feature_list,
    first_number,
    flag,
    inches,
    input_list,
    kwh,
    led_type,
    power,
    refresh,
    remote,
    resolution,
    response_time,
    rf_input,
    series,
    size,
    speaker_location,
    speakers,
    surround,
    three_d,
    tuner,
    vesa,
    viewing_angle,
    watts_per_channel,
    weight,
    wifi,
    yes_no,
)

DATASET_PATH = Path(__file__).parent.parent.parent / "data" / "TVs-all-merged.json"

# Maps every column of load_data() to a parser that turns its value into a list
# of "<prefix>:<value>" tokens (see feature_parsers.py). Keys meaning the same
# thing in different shops share a prefix, so e.g. "HDMI" (Newegg, "3 In"),
# "HDMI Inputs" (Best Buy, "3") and "Number of HDMI Ports:" (TheNerds, "3") all
# give "hdmi:3".
#
# None = not used. Reasons, in the comments below:
#   one shop   Only one shop has this property under any name. 97% of duplicate
#              pairs come from two different shops, so these tokens can never
#              match for them; they only enlarge the token sets and lower the
#              Jaccard similarity of true duplicates.
#   per shop   Shop-specific identifiers (UPC, ASIN, ...) or features that are likely
#              to be different for the same TVs in different stores.
#   label      Contains the model number, which is the evaluation label.
#   text       Free text / marketing copy; needs its own tokenization (like the title).
#   noise      Shipping info, dates, rankings, junk values.
#   projector  Specs of the one projector / cassette deck in the data.
#   1 product  Present on a single product only.

FEATURE_MAP: dict[str, Parser | None] = {
    "shop": None,  # same-shop tokens would make products from one shop look alike
    "url": None,  # per shop
    "modelID": None,  # label: not available to the method
    "title": None,  # text: tokenize separately
    "Screen Size Class": size,
    "DVI Inputs": None,  # one shop (Best Buy)
    "ENERGY STAR Certified": energy_star,
    "Ethernet Port": count("ethernet"),
    "Sleep Timer": flag("feature:sleep_timer"),
    "Width": inches("width"),
    "USB Port": count("usb"),
    "TV Type": combine(display, combo),
    "V-Chip": yes_no("vchip", other="yes"),  # "V-Chip 2.0", "Parental Control w/V-Chip"
    "Component Video Inputs": count("component"),
    "UPC": None,  # per shop
    "Screen Size (Measured Diagonally)": size,
    "Mount Bracket/VESA Pattern": vesa,
    "PC Inputs": count("vga"),
    "Aspect Ratio": aspect,
    "Audio Outputs": count("audio_out"),
    "Sound Leveler": flag("feature:sound_leveler"),
    "Media Card Slot": yes_no("card_slot"),
    "Weight": weight,
    "Vertical Resolution": resolution,
    "Composite Inputs": count("composite"),
    "Brightness": brightness,
    "Watts/Channel": watts_per_channel,
    "HDMI Inputs": count("hdmi"),
    "Maximum Resolution": resolution,
    "Screen Refresh Rate": refresh,
    "Product Height (with stand)": inches("height"),
    "Product Depth (without stand)": inches("depth"),
    "Warranty Terms - Labor": None,  # per shop
    "Warranty Terms - Parts": None,  # per shop
    "Estimated Yearly Operating Cost": None,  # one shop (Best Buy)
    "Product Height (without stand)": inches("height"),
    "Simulated Surround": surround,
    "Product Depth (with stand)": inches("depth"),
    "Energy Consumption (kWh/year)": kwh,
    "Headphone Jacks": count("headphone"),
    "Speaker Output Power": audio_power,
    "USB Input": count("usb"),
    "Speakers": speakers,
    "Headphone": count("headphone"),
    "Remote Control": remote,
    "Response Time": response_time,
    "Recommended Resolution": resolution,
    "Speaker Location": speaker_location,
    "HDMI": count("hdmi"),
    "Dynamic Contrast Ratio": contrast,
    "Output Power": audio_power,
    "Cabinet Color": color,
    "Screen Size": size,
    "Power Consumption": power(),
    "Brand": brand,
    "Viewing Angle": viewing_angle,
    "Feature": None,  # text, one shop (Newegg)
    "VESA": vesa,
    "Power Supply": None,  # one shop (Newegg)
    "PC Input": count("vga"),
    "Display Color": None,  # one shop (Newegg)
    "Language Options": None,  # one shop (Best Buy)
    "3D-Ready": three_d,
    "Remote Control Type": remote,
    "Smart Capable": yes_no("smart"),
    "DLNA": yes_no("dlna"),
    "Instant Content": apps,
    "RF Antenna Input": count("rf_in"),
    "Meta Title": None,  # label (brand + model number)
    "Installation Required NR": None,  # one shop (Best Buy)
    "Energy Star Compliant": energy_star,
    "Product Weight": weight,
    "Power Consumption (watts) Power On": power(),
    "Power Consumption (watts) Stand-by": power(standby=True),
    "Provider Product ID": None,  # per shop
    "Warranty Term - Parts": None,  # per shop
    "Other Features": feature_list,
    "Warranty Term - Labor": None,  # per shop
    "Product Width": inches("width"),
    "Meta Description": None,  # text
    "Series": series,
    "Component Video": count("component"),
    "Tuner": tuner,
    "Refresh Rate": refresh,
    "Composite A/V": count("composite"),
    "USB": count("usb"),
    "LED Technology": combine(const("display:led"), led_type),
    "Digital Audio": digital_audio,
    "LAN": count("ethernet"),
    "Wireless": wifi,
    "Weight Without Stand": weight,
    "Dimensions With Stand": dimensions,
    "Dimensions Without Stand": dimensions,
    "Other Connectors": rf_input,
    "Weight With Stand": weight,
    "Meta Keywords": None,  # text
    "Color": color,
    "Date first available at Amazon.com": None,  # noise
    "Product Dimensions:": dimensions_and_weight,
    "Display Technology": combine(display, led_type),
    "Display Size": size,
    "Shipping:": None,  # noise
    "Brand Name": brand,
    "Image Aspect Ratio": aspect,
    "ASIN:": None,  # per shop
    "Shipping Weight": None,  # box weight; one shop (Amazon)
    "Support Video Signal": None,  # one shop (Newegg)
    "Enhanced Motion": None,  # text, one shop (Newegg)
    "3DTV": three_d,
    "Smart TV": yes_no("smart", other="yes"),  # "Dual Core CPU", "Home Dashboard 2.0"
    "Channel Labeling": flag("feature:channel_labeling"),
    "Internet Connectable": yes_no("internet"),
    "url_feature": None,  # per shop
    "ENERGY STAR Qualified": energy_star,
    "iPod Dock": None,  # one shop (Best Buy), always "No"
    "Box Dimensions": None,  # box size; one shop (Best Buy)
    "Analog Audio": analog_audio_out,
    "Parts": None,  # per shop
    "Labor": None,  # per shop,
    "Regulatory Approvals": None,  # one shop (Newegg)
    "User Controls": None,  # text, one shop (Newegg)
    "Built-in Speakers": speakers,
    "Picture-In-Picture": flag("feature:picture_in_picture"),
    "Backlight System": display,  # CCFL -> lcd
    "Picture in Picture (PIP)": flag("feature:picture_in_picture"),
    "User Settings": None,  # text, one shop (Newegg)
    "Video Processor": None,  # one shop (Newegg)
    "Contrast Ratio": contrast,
    "S-Video": count("svideo"),
    "Dimensions": dimensions,
    "Panel": None,  # one shop (Newegg)
    "Pixel Pitch": None,  # one shop (Newegg)
    "Temperature Range": None,  # one shop (Newegg)
    "Internet Connection": yes_no("internet", other="yes"),  # "Wired / Wireless"
    "Stand": None,  # one shop (Newegg)
    "Speaker Configuration": speakers,
    "Batteries": None,  # remote batteries; one shop (Amazon)
    "3-D Ready": three_d,
    "Description": None,  # text
    "SD Card Slot": yes_no("card_slot"),
    "Flash Media": yes_no("card_slot", other="yes"),  # "Secure Digital (SD)"
    "Digital Tuner": None,  # one shop (Best Buy), only "Yes"
    "DVI Outputs": None,  # 1 product
    "Component Video Outputs": None,  # 1 product
    "Player Type": combo,
    "Playback Formats": None,  # one shop (Best Buy)
    "Optical Digital Audio Outputs": count("digital_audio_out"),
    "Height": inches("height"),
    "IEEE 1394 FireWire Port": None,  # 1 product
    "HDMI Outputs": None,  # 1 product
    "Depth": inches("depth"),
    "3-D Glasses Included": three_d,
    "Alarm Timer": flag("feature:alarm_timer"),
    "Estimated Yearly Electricity Use (kWh)": kwh,
    "AM/FM Tuner": None,  # one shop (Best Buy)
    "Green Compliance": energy_star,
    "A/V Outputs": None,  # one shop (Best Buy)
    "Composite Video Inputs": count("composite"),
    "Widgets": None,  # text, one shop (Newegg)
    "Front/Side Inputs": None,  # one shop (Newegg), always "Side"
    "Touchscreen": None,  # one shop (Best Buy)
    "Compatibility": None,  # one shop (Best Buy)
    "VGA Input": count("vga"),
    "DVI-D with HDCP Input": None,  # one shop (Best Buy)
    "Inputs": input_list,
    "Antiglare Coating": None,  # one shop (Best Buy)
    "Display Type": display,
    "Native Resolution": resolution,
    "HDMI Input": count("hdmi"),
    "Speakers Included": speakers,
    "Monitor Type": display,
    "Assembly Required": None,  # one shop (Best Buy)
    "Tilt": None,  # one shop (Best Buy)
    "DVI-D Input": None,  # one shop (Best Buy)
    "Gaming Series": None,  # 1 product
    "Panel Life": None,  # one shop (Newegg)
    "Type": display,  # "Plasma TV", "LED-LCD TV"; "Consumer"/"Commercial" give nothing
    "Best Buy Exclusive": None,  # one shop (Best Buy)
    "S-Video Inputs": count("svideo"),
    "Product Height": inches("height"),
    "Product Depth": inches("depth"),
    "3D Technology": three_d,
    "Color Name": color,
    "Best Sellers Rank": None,  # noise
    "Shipping": None,  # noise
    "Product Dimensions": dimensions,
    "Item Weight": weight,
    "Number of Component Outputs": None,  # junk values ("Optical", "HDMI")
    "Date First Available": None,  # noise
    "ASIN": None,  # per shop
    "Specification Met": energy_star,
    "Smart Device Capabilities": None,  # one shop (Best Buy)
    "Normal Mode Lamp Life:": None,  # projector
    "Manufacturer:": brand,
    "Composite Video:": count("composite"),
    "Minimum Lens Aperture:": None,  # projector
    "Video Signal Standard:": resolution,  # "HDTV 1080p"
    "Input Scan Format:": None,  # projector
    "Vertical Keystone Correction:": None,  # projector
    "Parts Warranty/Labor:": None,  # projector
    "Form Factor:": None,  # projector
    "Component Video:": count("component"),
    "Number of Speakers:": speakers,
    "Manufacturer Part Number:": None,  # label
    "Economy Mode Lamp Life:": None,  # projector
    "Diagonal Image Size:": None,  # projector
    "Color Supported:": None,  # 1 product
    "Native Resolution:": resolution,
    "Green Compliant:": None,  # one shop (TheNerds), always "Yes"
    "Ethernet Technology:": count("ethernet"),
    "Throw Ratio:": None,  # projector
    "Speaker Output Mode:": None,  # cassette deck
    "Green Compliance Certificate/Authority:": energy_star,
    "Zoom Type:": None,  # projector
    "Lamp Type:": None,  # projector
    "Output Scan Format:": None,  # projector
    "Brand Name:": brand,
    "VGA In:": count("vga"),
    "Input Voltage:": None,  # projector
    "Manual Zoom Factor:": None,  # projector
    "Video Signal Format:": None,  # projector
    "Maximum Horizontal Sync:": None,  # projector
    "Platform Supported:": None,  # projector
    "HDMI:": count("hdmi"),
    "Depth:": inches("depth"),
    "Speaker Output Power:": audio_power,
    "Operating Power Consumption:": power(),
    "Maximum Vertical Sync:": None,  # projector
    "Lamp Power:": None,  # projector
    "Limited Warranty:": None,  # per shop
    "Contrast Ratio:": contrast,
    "Package Contents:": None,  # text
    "Native Aspect Ratio:": aspect,
    "Weight (Approximate):": weight,
    "Height:": inches("height"),
    "Product Series:": series,
    "Graphic Mode:": None,  # projector
    "Manufacturer Website Address:": None,  # one shop (TheNerds)
    "Maximum Lens Aperture:": None,  # projector
    "Width:": inches("width"),
    "USB:": count("usb"),
    "Network (RJ-45):": count("ethernet"),
    "Number of HDMI Ports:": count("hdmi"),
    "Uniformity:": None,  # projector
    "Projection Method:": None,  # projector
    "Product Type:": display,
    "Product Model:": None,  # label
    "Minimum Projection Distance:": None,  # projector
    "Number of Lamps:": None,  # projector
    "Product Name:": None,  # text (contains the model number)
    "Maximum Projection Distance:": None,  # projector
    "Standard Mode Brightness:": None,  # projector
    "Certifications & Standards:": None,  # projector
    "Wi-Fi:": wifi,
    "Maximum Resolution:": resolution,
    "Scan Format:": resolution,
    "Digital Audio Output:": count("digital_audio_out"),
    "Standard Refresh Rate:": refresh,
    "Screen Size:": size,
    "Standby Power Consumption:": power(standby=True),
    "Width with Stand:": inches("width"),
    "Number of USB Ports:": count("usb"),
    "DLNA Certified:": yes_no("dlna"),
    "PC Streaming:": None,  # one shop (TheNerds)
    "Response Time:": response_time,
    "Internet Access:": yes_no("internet"),
    "Remote Control Included:": remote,  # always "Yes", so gives nothing
    "Streaming Service:": apps,
    "Slimline:": None,  # one shop (TheNerds)
    "Ethernet:": count("ethernet"),
    "Digital Tuner:": tuner,
    "Media Player:": None,  # one shop (TheNerds)
    "Bluetooth:": None,  # one shop (TheNerds)
    "Aspect Ratio:": aspect,
    "Videocall:": None,  # one shop (TheNerds)
    "Sound System:": surround,
    "HDMI Version:": None,  # one shop (TheNerds)
    "Vertical Viewing Angle:": first_number("view_v"),
    "Weight with Stand (Approximate):": weight,
    "Features:": feature_list,
    "Smart TV:": yes_no("smart"),
    "RMS Output Power:": audio_power,
    "Enhanced Refresh Rate:": refresh,
    "Horizontal Viewing Angle:": first_number("view_h"),
    "Depth with Stand:": inches("depth"),
    "Wi-Fi Standard:": wifi,
    "Dynamic Contrast Ratio:": contrast,
    "Speakers:": speakers,
    "3D Glasses Required:": None,  # one shop (TheNerds)
    "VESA Mount Standard:": vesa,
    "Height with Stand:": inches("height"),
    "Backlight Technology:": combine(display, led_type),
    "BD Live": None,  # 1 product
    "Wi-Fi Built In": None,  # 1 product, "No" (could still be Wi-Fi ready)
    "Surround Sound Decoders": None,  # 1 product
    "Wi-Fi Ready": None,  # 1 product, "No" (could still be built in)
    "Features": feature_list,
    "Video": input_list,  # "Composite, Component"
    "HDCP Ready": None,  # one shop (Newegg), always "Yes"
    "Plasma Panel": const("display:plasma"),
    "Video Outputs": None,  # one shop (Best Buy)
    "Front A/V Inputs": None,  # one shop (Best Buy)
    "Shipping Advisory": None,  # noise
    "Output Wattage": audio_power,
    "Memory Card Slot": yes_no("card_slot", other="yes"),  # "SD Card Slot (SDXC)"
    "Energy Consumption per Year:": kwh,
    "Built-In Player": combo,
    "Item Display Height": inches("height"),
    "USB Standard:": count("usb"),
    "Image Contrast Ratio": contrast,
    "Frequency Response Curve": None,  # 1 product
    "Special Features": feature_list,
    "VGA:": count("vga"),
    "Native Contrast Ratio:": contrast,
    "Analog Tuner:": tuner,
    "Battery Included:": None,  # one shop (TheNerds)
    "Headphone:": count("headphone"),
    "Comb Filter:": None,  # 1 product
    "Brightness:": brightness,
    "View Angle": viewing_angle,
    "Speaker Type": speakers,
    "Motion Interpolation Technology:": refresh,  # "240Hz Perfect Motion Rate"
    "Parental Control:": yes_no("vchip", other="yes"),  # always "V-chip"
    "Speaker Count": speakers,
    "Resolution": resolution,
    "Blu Ray Combo": flag("combo:bluray"),
    "DVD Combo": flag("combo:dvd"),
    "User Control": None,  # one shop (Newegg)
    "Color:": color,
    "Product Line:": series,
    "Discontinued by manufacturer": None,  # noise
    "Compatible Models": None,  # 1 product (3D kit)
    "Working Time": None,  # 1 product (3D glasses)
    "Package Content": None,  # 1 product (3D kit)
    "Projector Type": None,  # projector
    "Lamp Type": None,  # projector
    "HDTV Capability": None,  # 1 product
    "3D Type:": three_d,
    "TV Tuner": None,  # 1 product
    "TV/Cable Ready": None,  # 1 product
    "Horizontal Frequency": None,  # 1 product (monitor)
    "Vertical Frequency": None,  # 1 product (monitor)
    "Antenna Included": None,  # 1 product
    "Additional Information:": None,  # cassette deck
    "Power Consumption:": power(),
    "Interfaces/Ports:": None,  # cassette deck
    "Motor:": None,  # cassette deck
    "Capacity:": None,  # cassette deck
    "Player Mechanism:": None,  # cassette deck
    "Signal to Noise Ratio (SNR):": None,  # cassette deck
    "Humidity Range": None,  # one shop (Newegg)
    "Connectors": combine(rf_input, input_list),
    "Diagonal Size": size,
    "Combo Player": combo,
    "HDMI Connection": count("hdmi"),
}

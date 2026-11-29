//+------------------------------------------------------------------+
//|                                               APEX_JsonLite.mqh  |
//|              Lightweight Flat JSON Reader/Writer for APEX Bridge |
//+------------------------------------------------------------------+
#ifndef APEX_JSON_LITE_MQH
#define APEX_JSON_LITE_MQH

string ApexJsonGetString(const string json, const string key, const string def_val = "")
  {
   string pattern = "\"" + key + "\"";
   int pos = StringFind(json, pattern);
   if(pos < 0)
      return def_val;
   int colon = StringFind(json, ":", pos + StringLen(pattern));
   if(colon < 0)
      return def_val;
   int len = StringLen(json);
   int i = colon + 1;
   while(i < len && (StringGetCharacter(json, i) == ' ' || StringGetCharacter(json, i) == '\t' || StringGetCharacter(json, i) == '\r' || StringGetCharacter(json, i) == '\n'))
      i++;
   if(i >= len)
      return def_val;
   if(StringGetCharacter(json, i) == '"')
     {
      int start = i + 1;
      int end = StringFind(json, "\"", start);
      if(end < 0)
         return def_val;
      return StringSubstr(json, start, end - start);
     }
   int end = i;
   while(end < len)
     {
      ushort ch = StringGetCharacter(json, end);
      if(ch == ',' || ch == '}' || ch == '\r' || ch == '\n')
         break;
      end++;
     }
   string raw = StringSubstr(json, i, end - i);
   StringTrimLeft(raw);
   StringTrimRight(raw);
   return raw;
  }

double ApexJsonGetDouble(const string json, const string key, const double def_val = 0.0)
  {
   string raw = ApexJsonGetString(json, key, "");
   if(raw == "" || raw == "null")
      return def_val;
   return StringToDouble(raw);
  }

long ApexJsonGetLong(const string json, const string key, const long def_val = 0)
  {
   string raw = ApexJsonGetString(json, key, "");
   if(raw == "" || raw == "null")
      return def_val;
   return StringToInteger(raw);
  }

bool ApexJsonGetBool(const string json, const string key, const bool def_val = false)
  {
   string raw = ApexJsonGetString(json, key, "");
   StringToLower(raw);
   if(raw == "true")
      return true;
   if(raw == "false")
      return false;
   return def_val;
  }

string ApexReadCommonTextFile(const string rel_path)
  {
   int handle = FileOpen(rel_path, FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON | FILE_SHARE_READ | FILE_SHARE_WRITE);
   if(handle == INVALID_HANDLE)
      return "";
   string content = "";
   while(!FileIsEnding(handle))
     {
      content += FileReadString(handle) + "\n";
     }
   FileClose(handle);
   return content;
  }

bool ApexWriteCommonTextFile(const string rel_path, const string content)
  {
   int handle = FileOpen(rel_path, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(handle == INVALID_HANDLE)
      return false;
   FileWriteString(handle, content);
   FileClose(handle);
   return true;
  }

#endif // APEX_JSON_LITE_MQH
